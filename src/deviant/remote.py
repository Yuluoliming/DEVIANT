"""Streaming access to remote ROOT files on the CERN Open Data portal.

Only the baskets of the branches we need are fetched (HTTP range requests, merged and run in parallel),
kept in memory for one entry chunk, and handed to uproot as a seekable file object.  Nothing is written to disk.
"""
from __future__ import annotations

import bisect
import concurrent.futures as cf
import contextlib
import http.client
import io
import threading
import time
import urllib.parse
import urllib.request

import uproot

DEFAULT_STREAMS = 16


class SparseHTTPFile(io.RawIOBase):
    """Read-only, seekable view of a remote file that serves reads from prefetched byte ranges.

    Each of the `streams` fetch threads keeps one persistent (keep-alive) HTTP connection, so a range request costs
    one round trip instead of TCP + TLS set-up and a fresh slow start (measured on opendata.cern.ch: 0.32 -> 0.66 MB/s
    per stream for 1 MB pieces).  The number of open connections per file is therefore `streams` (plus one in the
    calling thread for rare cache misses)."""

    retry_sleep = 1.0   # seconds; scaled by 1, 4, 7, ... for the 2nd, 3rd, ... retry

    def __init__(self, url: str, streams: int = DEFAULT_STREAMS, timeout: float = 180.0, gate=None):
        """gate: optional semaphore (threading or multiprocessing) held for the duration of every request, so that
        several files/processes can share one cap on concurrent transfers."""
        super().__init__()
        self.url, self.streams, self.timeout = url, streams, timeout
        self.gate = gate
        u = urllib.parse.urlsplit(url)
        self._conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        self._netloc, self._path = u.netloc, u.path + (f"?{u.query}" if u.query else "")
        self._tls = threading.local()
        self._conns: list = []          # every connection opened, so shutdown() can close them
        self._ex: cf.ThreadPoolExecutor | None = None
        self._starts: list[int] = []   # sorted, non-overlapping cached pieces
        self._data: list[bytes] = []
        self._lock = threading.Lock()
        self.pos = 0
        self.n_requests = 0
        self.n_connections = 0
        self.bytes_fetched = 0
        self.misses = 0
        self.size = self._probe_size()

    # --- network -------------------------------------------------------------------------------------------
    def _probe_size(self, tries: int = 3) -> int:
        """File size from a 4-byte range request.  The request counts against the transfer budget like any other
        (it holds a gate permit while in flight), so opening files never exceeds the cap."""
        for k in range(tries):
            try:
                with self.gate if self.gate is not None else contextlib.nullcontext():
                    with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": "bytes=0-3"}),
                                                timeout=self.timeout) as r:
                        r.read()
                        return int(r.headers["Content-Range"].split("/")[-1])
            except (OSError, KeyError, ValueError):
                if k == tries - 1:
                    raise
                time.sleep(self.retry_sleep * (1 + k))

    def _conn(self):
        c = getattr(self._tls, "conn", None)
        if c is None:
            c = self._conn_cls(self._netloc, timeout=self.timeout)
            self._tls.conn = c
            with self._lock:
                self._conns.append(c)
                self.n_connections += 1
        return c

    def _drop_conn(self) -> None:
        c = getattr(self._tls, "conn", None)
        self._tls.conn = None
        if c is not None:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass

    def _get(self, a: int, b: int, tries: int = 6) -> tuple[int, bytes]:
        err = None
        for k in range(tries):
            try:
                with self.gate if self.gate is not None else contextlib.nullcontext():
                    c = self._conn()
                    c.request("GET", self._path, headers={"Range": f"bytes={a}-{b - 1}"})
                    r = c.getresponse()
                    d = r.read()
                if r.will_close:
                    self._drop_conn()
                cr = r.getheader("Content-Range") or ""
                if r.status != 206:
                    err = IOError(f"HTTP {r.status} (expected 206)")
                    self._drop_conn()
                elif not cr.startswith(f"bytes {a}-{b - 1}/"):
                    err = IOError(f"Content-Range {cr!r} for request {a}-{b - 1}")
                    self._drop_conn()
                elif len(d) != b - a:
                    err = IOError(f"short read {len(d)} of {b - a}")
                    self._drop_conn()
                else:
                    with self._lock:
                        self.n_requests += 1
                        self.bytes_fetched += len(d)
                    return a, d
            except Exception as e:  # noqa: BLE001  (stale keep-alive, reset, timeout: reconnect and retry)
                err = e
                self._drop_conn()
            if k:   # the first retry is immediate: a server-closed idle connection is the common cause
                time.sleep(self.retry_sleep * (1 + 3 * (k - 1)))
        raise IOError(f"range {a}-{b} of {self.url}: {err}")

    def _pool(self) -> cf.ThreadPoolExecutor:
        if self._ex is None:
            self._ex = cf.ThreadPoolExecutor(self.streams, thread_name_prefix="fetch")
        return self._ex

    def shutdown(self) -> None:
        """Stop the fetch threads and close every connection (call when done with the file)."""
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)
            self._ex = None
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        self._tls = threading.local()

    def _uncovered(self, a: int, b: int):
        """Parts of [a, b) not in the cache."""
        out, i = [], max(bisect.bisect(self._starts, a) - 1, 0)
        cur = a
        while cur < b and i < len(self._starts):
            s, e = self._starts[i], self._starts[i] + len(self._data[i])
            if e <= cur:
                i += 1; continue
            if s > cur:
                out.append((cur, min(s, b)))
            cur = max(cur, e); i += 1
        if cur < b:
            out.append((cur, b))
        return out

    def _insert(self, a: int, d: bytes) -> None:
        # callers only insert ranges that are not cached, so pieces never overlap
        i = bisect.bisect(self._starts, a)
        self._starts.insert(i, a)
        self._data.insert(i, d)

    def _insert_new(self, a: int, d: bytes) -> None:
        """Insert only the parts of [a, a+len(d)) that are not cached yet (a cache miss may have filled some)."""
        for x, y in self._uncovered(a, a + len(d)):
            self._insert(x, d if (x, y) == (a, a + len(d)) else d[x - a: y - a])

    def _plan(self, ranges, gap: int, max_piece: int) -> list[tuple[int, int]]:
        """Merge neighbouring ranges (gap), drop what is cached, split what is longer than max_piece."""
        merged: list[list[int]] = []
        for a, b in sorted(ranges):
            if merged and a - merged[-1][1] <= gap and b - merged[-1][0] <= max_piece:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        pieces = []
        for a, b in merged:
            for x, y in self._uncovered(a, b):
                while y - x > max_piece:
                    pieces.append((x, x + max_piece)); x += max_piece
                pieces.append((x, y))
        return pieces

    def prefetch(self, ranges, gap: int = 256_000, max_piece: int = 4_000_000) -> int:
        """Fetch byte ranges [(start, stop), ...]; neighbouring ranges are merged, large ones split."""
        pieces = self._plan(ranges, gap, max_piece)
        for a, d in self._pool().map(lambda p: self._get(*p), pieces):
            self._insert_new(a, d)
        return len(pieces)

    def prefetch_async(self, ranges, gap: int = 256_000, max_piece: int = 4_000_000):
        """Start fetching ranges in the background and return a handle for finish_prefetch.  The cache is not touched
        until then, so the caller may keep reading (decoding) the current chunk meanwhile.  Must be called from the
        thread that reads the file."""
        pieces = self._plan(ranges, gap, max_piece)
        return list(ranges), [self._pool().submit(self._get, *p) for p in pieces]

    def finish_prefetch(self, handle, drop: bool = True) -> int:
        """Wait for a prefetch_async handle; drop cached pieces unrelated to its ranges (if drop), then cache the
        new pieces.  Parts that were cached when the fetch was planned stay cached, because the pieces holding them
        intersect the handle's ranges."""
        ranges, futs = handle
        got = [f.result() for f in futs]
        if drop:
            self.drop_except(ranges)
        for a, d in got:
            self._insert_new(a, d)
        return len(got)

    def drop_except(self, keep_ranges) -> None:
        """Free cached pieces that intersect none of keep_ranges (bounds memory between chunks).
        Pieces below 1 MB offset (file header, streamers) are always kept."""
        ks = sorted(keep_ranges)
        starts = [x for x, _ in ks]
        ends_max, m = [], -1
        for _, y in ks:
            m = max(m, y); ends_max.append(m)
        keep_s, keep_d = [], []
        for a, d in zip(self._starts, self._data):
            b = a + len(d)
            j = bisect.bisect_left(starts, b) - 1  # ranges starting before b
            if a < 1_000_000 or (j >= 0 and ends_max[j] > a):
                keep_s.append(a); keep_d.append(d)
        self._starts, self._data = keep_s, keep_d

    def cached_bytes(self) -> int:
        return sum(len(d) for d in self._data)

    # --- file object interface -----------------------------------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        a, e = self.pos, min(self.pos + n, self.size)
        missing = self._uncovered(a, e)
        if missing:
            # not prefetched (file header, streamers, TTree metadata): fetch at least 64 kB and keep it
            self.misses += 1
            for x, y in missing:
                y2 = min(max(y, x + 65_536), self.size)
                for u, v in self._uncovered(x, y2):
                    _, d = self._get(u, v)
                    self._insert(u, d)
        out, cur = [], a
        i = bisect.bisect(self._starts, a) - 1
        while cur < e:
            s, d = self._starts[i], self._data[i]
            out.append(d[cur - s: min(e, s + len(d)) - s])
            cur = min(e, s + len(d)); i += 1
        self.pos = e
        return b"".join(out) if len(out) > 1 else out[0]

    def readinto(self, b) -> int:
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def leaf_basket_ranges(branch, start: int, stop: int):
    """Byte ranges of the baskets of one (leaf) branch that overlap entries [start, stop)."""
    out = []
    seeks, nbytes, offs = branch.member("fBasketSeek"), branch.member("fBasketBytes"), branch.entry_offsets
    for i in range(branch.num_baskets):
        if offs[i + 1] <= start or offs[i] >= stop:
            continue
        if seeks[i] > 0:
            out.append((int(seeks[i]), int(seeks[i] + nbytes[i])))
    return out


def all_leaves(branch):
    out, todo = [], [branch]
    while todo:
        b = todo.pop()
        if len(b.branches):
            todo += list(b.branches)
        else:
            out.append(b)
    return out


class RemoteTree:
    """uproot TTree on a SparseHTTPFile, with chunk-wise prefetch of the requested branches."""

    def __init__(self, url: str, streams: int = DEFAULT_STREAMS, tree: str = "Events", gate=None):
        self.url = url
        self.src = SparseHTTPFile(url, streams=streams, gate=gate)
        self.file = uproot.open(self.src)
        self.tree = self.file[tree]
        self.num_entries = self.tree.num_entries

    def prefetch(self, leaves, start: int, stop: int) -> int:
        ranges = []
        for leaf in leaves:
            ranges += leaf_basket_ranges(leaf, start, stop)
        self.src.drop_except(ranges)
        return self.src.prefetch(ranges)
