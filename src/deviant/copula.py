"""Deterministic-hash Bernoulli copula for (correlated) MC track dropping (plan section 2B, configs/stage1b_rules.json).

  a_i = min(1, 0.95 s_i);  group g = (event, jet, gap, cell);  B_g = [U('B', g) < rho]
  keep track i  <=>  (B_g ? U('Vg', g) : U('Vi', track_i)) < a_i

Single-track survival is exactly a_i; two tracks of one group with equal a have loss correlation exactly rho.  All
uniforms come from splitmix64 hashes of integer keys, so a scenario is reproducible and two scenarios evaluated with the
same keys are coupled (a track kept at a smaller a_i is also kept at a larger one)."""
from __future__ import annotations

import numpy as np

_M = np.uint64(0xFFFFFFFFFFFFFFFF)
TAGS = {"base": 0x51A9E, "B": 0xB0B, "Vg": 0x76E, "Vi": 0x761, "run": 0x2B1}


def splitmix64(x):
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def hash_keys(tag, *cols):
    """64-bit hash of a tag and integer key columns (broadcast)."""
    n = max(np.size(c) for c in cols) if cols else 1
    h = splitmix64(np.full(n, TAGS[tag] if isinstance(tag, str) else tag, np.uint64))
    for c in cols:
        c = np.asarray(c)
        c = c.astype(np.int64).view(np.uint64) if c.dtype.kind in "iub" else np.asarray(c, np.uint64)
        h = splitmix64(h ^ c)
    return h


def uniform(tag, *cols):
    """U(0, 1) from the top 53 bits of the hash."""
    return (hash_keys(tag, *cols) >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def keep(a, rho, group_keys, track_keys, salt=0):
    """Boolean survival per track.  group_keys / track_keys: tuples of integer arrays (one entry per track)."""
    a = np.minimum(np.asarray(a, float), 1.0)
    vi = uniform(TAGS["Vi"] + salt, *track_keys)
    if rho <= 0:
        return vi < a
    b = uniform(TAGS["B"] + salt, *group_keys) < rho
    vg = uniform(TAGS["Vg"] + salt, *group_keys)
    return np.where(b, vg, vi) < a


def baseline_keep(track_keys, p=0.95):
    """The 0.95 baseline pre-drop of every MC track (independent, own hash 'base')."""
    return uniform("base", *track_keys) < p
