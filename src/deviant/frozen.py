"""Frozen inputs: files that must never change once frozen (the K_S0 cuts, the closure manifest, the PU recipe, the
closure judgement rules).  configs/freeze_log.json records, per file, its sha256 and when it was frozen; every reader
calls load_frozen(), which refuses a file whose content no longer matches.  Frozen files are also made read-only."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "configs" / "freeze_log.json"


class FrozenError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _read_log(log: Path) -> dict:
    return json.loads(log.read_text()) if log.exists() else {"entries": []}


def entry(path: Path, log: Path = LOG) -> dict | None:
    rel = _rel(path)
    m = [e for e in _read_log(log)["entries"] if e["file"] == rel]
    return m[-1] if m else None


def make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def freeze(path: Path, note: str, log: Path = LOG, frozen_at: str | None = None) -> dict:
    """Record path's sha256 in the freeze log and make it read-only.  Re-freezing identical content is a no-op;
    different content for an already frozen file is refused."""
    path = Path(path)
    h = sha256(path)
    old = entry(path, log)
    if old is not None:
        if old["sha256"] != h:
            raise FrozenError(f"{_rel(path)} is already frozen with sha256 {old['sha256'][:12]}..., now {h[:12]}...")
        make_read_only(path)
        return old
    d = _read_log(log)
    e = dict(file=_rel(path), sha256=h, bytes=path.stat().st_size,
             frozen_at=frozen_at or time.strftime("%Y-%m-%d %H:%M:%S"), logged_at=time.strftime("%Y-%m-%d %H:%M:%S"), note=note)
    d["entries"].append(e)
    if log.exists():
        os.chmod(log, stat.S_IREAD | stat.S_IWRITE)
    tmp = log.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(log)
    make_read_only(path)
    return e


def verify(path: Path, log: Path = LOG) -> dict:
    e = entry(path, log)
    if e is None:
        raise FrozenError(f"{_rel(path)} is not in the freeze log")
    h = sha256(path)
    if h != e["sha256"]:
        raise FrozenError(f"{_rel(path)} changed since it was frozen at {e['frozen_at']}: sha256 {h[:12]}... != {e['sha256'][:12]}...")
    return e


def load_frozen(path: Path, log: Path = LOG) -> dict:
    """json.loads of a frozen file after checking its hash against the freeze log."""
    verify(path, log)
    return json.loads(Path(path).read_text())


def guard_write(path: Path, log: Path = LOG) -> None:
    """Raise if path exists or is frozen: scripts that create frozen inputs call this before writing."""
    path = Path(path)
    if entry(path, log) is not None:
        raise FrozenError(f"{_rel(path)} is frozen; refusing to overwrite it")
    if path.exists():
        raise FrozenError(f"{_rel(path)} exists; refusing to overwrite it (write to a new file instead)")
