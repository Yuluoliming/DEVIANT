"""SparseHTTPFile against a local HTTP/1.1 Range server: byte-exact reads, persistent connections, background
prefetch with an interleaved cache miss, reconnect after server-side close, loud failure on bad responses."""
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deviant.remote import SparseHTTPFile  # noqa: E402

DATA = os.urandom(3_000_000)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_cfg: dict = {}

    def setup(self):
        super().setup()
        with self.server.lock:
            self.server.n_conn += 1
        self.n_here = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        cfg = self.server.cfg
        with self.server.lock:
            self.server.inflight += 1
            self.server.max_inflight = max(self.server.max_inflight, self.server.inflight)
        self._counted = True
        try:
            self._serve(cfg)
        finally:
            self._leave()

    def _leave(self):
        """A request stops counting as in flight just before its last byte is sent: the client cannot have finished
        (and handed its gate permit on) before that, so the count never shows a spurious overlap."""
        if self._counted:
            self._counted = False
            with self.server.lock:
                self.server.inflight -= 1

    def _serve(self, cfg):
        if cfg.get("delay"):
            import time
            time.sleep(cfg["delay"])
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
        body = DATA[a: b + 1]
        self.n_here += 1
        close = cfg.get("close_every") and self.n_here % cfg["close_every"] == 0
        status = cfg.get("status", 206)
        cr = f"bytes {a + cfg.get('cr_shift', 0)}-{b}/{len(DATA)}"
        self.send_response(status)
        self.send_header("Content-Range", cr)
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body[:-1])
        self.wfile.flush()
        self._leave()
        self.wfile.write(body[-1:])
        if close:
            self.close_connection = True


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.lock, srv.n_conn, srv.cfg = threading.Lock(), 0, {}
    srv.inflight = srv.max_inflight = 0
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}/f.root"
    srv.shutdown()
    srv.server_close()


def ranges_of(n, size, seed):
    import random
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        a = rnd.randrange(0, len(DATA) - size)
        out.append((a, a + rnd.randrange(1, size)))
    return out


def check_cache(f):
    for (s1, d1), s2 in zip(zip(f._starts, f._data), f._starts[1:]):
        assert s1 + len(d1) <= s2, "cached pieces overlap"


def test_prefetch_reads_exact_bytes_on_persistent_connections(server):
    srv, url = server
    f = SparseHTTPFile(url, streams=4)
    rr = ranges_of(200, 20_000, 1)
    n = f.prefetch(rr, gap=5_000, max_piece=100_000)
    assert n == f.n_requests > 4
    for a, b in rr:
        f.seek(a)
        assert f.read(b - a) == DATA[a:b]
    assert f.misses == 0
    assert f.n_connections <= 4
    # probe (urllib, 1) + the four fetch threads; nothing reconnects
    assert srv.n_conn <= 1 + 4
    check_cache(f)
    f.shutdown()


def test_async_prefetch_with_interleaved_miss(server):
    srv, url = server
    f = SparseHTTPFile(url, streams=3)
    c1 = [(100_000 + 3000 * i, 100_000 + 3000 * i + 2000) for i in range(50)]
    c2 = [(240_000 + 3000 * i, 240_000 + 3000 * i + 2000) for i in range(50)]   # overlaps the tail of c1
    h = f.prefetch_async(c1, gap=1000)
    f.finish_prefetch(h)
    h2 = f.prefetch_async(c2, gap=1000)
    for a, b in c1:                      # "decode" chunk 1 while chunk 2 is in flight
        f.seek(a)
        assert f.read(b - a) == DATA[a:b]
    f.seek(260_500)                      # a miss inside chunk 2's planned pieces (fills 64 kB)
    assert f.read(10) == DATA[260_500:260_510]
    assert f.misses == 1
    f.finish_prefetch(h2)
    check_cache(f)
    for a, b in c2:
        f.seek(a)
        assert f.read(b - a) == DATA[a:b]
    assert f.misses == 1
    # pieces unrelated to chunk 2 are gone (except the always-kept first MB, which here is all of them)
    f.shutdown()


def test_drop_after_finish_keeps_only_needed(server):
    srv, url = server
    f = SparseHTTPFile(url, streams=2)
    c1 = [(1_200_000, 1_210_000), (1_500_000, 1_510_000)]
    c2 = [(1_505_000, 1_520_000), (2_000_000, 2_010_000)]
    f.finish_prefetch(f.prefetch_async(c1, gap=0))
    f.finish_prefetch(f.prefetch_async(c2, gap=0))
    assert all(not (s < 1_210_000 and s + len(d) > 1_200_000) for s, d in zip(f._starts, f._data))
    for a, b in c2:
        f.seek(a)
        assert f.read(b - a) == DATA[a:b]
    assert f.misses == 0
    f.shutdown()


def test_reconnects_when_server_closes(server):
    srv, url = server
    srv.cfg["close_every"] = 3
    f = SparseHTTPFile(url, streams=2)
    rr = ranges_of(60, 10_000, 2)
    f.prefetch(rr, gap=0, max_piece=50_000)
    for a, b in rr:
        f.seek(a)
        assert f.read(b - a) == DATA[a:b]
    assert f.n_connections > 2
    f.shutdown()


@pytest.mark.parametrize("cfg", [{"status": 200}, {"cr_shift": 7}])
def test_bad_response_raises(server, cfg):
    srv, url = server
    f = SparseHTTPFile(url, streams=1)
    f.retry_sleep = 0.0
    srv.cfg.update(cfg)
    with pytest.raises(IOError):
        f.prefetch([(10_000, 20_000)], gap=0)
    f.shutdown()


def test_gate_caps_transfers_in_flight(server):
    srv, url = server
    srv.cfg["delay"] = 0.02
    gate = threading.BoundedSemaphore(2)
    files = [SparseHTTPFile(url, streams=6, gate=gate) for _ in range(2)]
    srv.max_inflight = 0
    hs = [f.prefetch_async(ranges_of(40, 5_000, 10 + i), gap=0, max_piece=20_000) for i, f in enumerate(files)]
    for f, h in zip(files, hs):
        f.finish_prefetch(h)
    assert srv.max_inflight == 2
    for f in files:
        f.shutdown()


def _fetch_in_child(url):
    from deviant.remote import SparseHTTPFile as S
    import test_remote as T
    f = S(url, streams=6, gate=T._CHILD_GATE)
    f.prefetch(ranges_of(30, 5_000, 99), gap=0, max_piece=20_000)
    f.shutdown()
    return f.n_requests


_CHILD_GATE = None


def _init_child(g):
    global _CHILD_GATE
    _CHILD_GATE = g


def test_gate_shared_across_processes(server):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    srv, url = server
    srv.cfg["delay"] = 0.02
    ctx = mp.get_context("spawn")
    gate = ctx.BoundedSemaphore(3)
    with ProcessPoolExecutor(3, mp_context=ctx, initializer=_init_child, initargs=(gate,)) as ex:
        srv.max_inflight = 0
        n = list(ex.map(_fetch_in_child, [url] * 3))
    assert all(k > 0 for k in n)
    assert srv.max_inflight == 3
