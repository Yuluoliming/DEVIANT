"""Stage 2B out-of-model truth families (configs/stage2b_rules.json 'task5_toys', frozen).
toy i = 0..199: family f = i // 40 + 1 (F1..F5), j = i % 40, rng = np.random.default_rng(20261218 + 1000 f + j).
S_true(spec, r, d0, pt, eta, phi) is a function of physical track variables only (never drawn from cov_total), clipped to
[0.5, 1 / 0.85]."""
from __future__ import annotations

import numpy as np

FAM = {1: "F1_step", 2: "F2_layers", 3: "F3_pt", 4: "F4_blocks", 5: "F5_corr_extra"}
N_PER = 40
SMIN, SMAX = 0.5, 1 / 0.85
BANDS = [(2.9, 4.4), (6.4, 7.6), (9.6, 11.2), (15.0, 17.0), (20.5, 23.5)]


def toy_spec(i):
    f, j = i // N_PER + 1, i % N_PER
    rng = np.random.default_rng(20261218 + 1000 * f + j)
    s = dict(toy=int(i), family=FAM[f], f=f, j=j)
    sign = lambda: 1.0 if rng.random() < 0.5 else -1.0   # noqa: E731
    if f == 1:
        if rng.random() < 0.5:
            s.update(kind="r_step", r0=float(rng.uniform(5, 22)))
        else:
            s.update(kind="d0_step", d0=float(rng.uniform(0.3, 3.0)))
        s["delta"] = float(sign() * rng.uniform(0.04, 0.12))
    elif f == 2:
        s["deltas"] = rng.uniform(-0.10, 0.08, len(BANDS)).tolist()
    elif f == 3:
        if rng.random() < 0.5:
            a = sign() * rng.uniform(0.03, 0.10)
            s.update(kind="saturation", p0=float(rng.uniform(2.5, 12.0)), a=float(a),
                     c=[1.0, float(rng.uniform(0.3, 1.0)), float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5))])
        else:
            s.update(kind="bend", a=float(rng.uniform(-0.06, 0.06)), c2=float(rng.uniform(-0.025, 0.025)))
    elif f == 4:
        nb = int(rng.integers(2, 6))
        s["blocks"] = [dict(phi0=float(rng.uniform(0, 2 * np.pi)), eta0=float(rng.uniform(-2.4, 1.6)), r0=float(rng.uniform(4.4, 20.0)),
                            dr=float(rng.uniform(3, 10)), loss=float(rng.uniform(0.05, 0.15))) for _ in range(nb)]
    else:
        s.update(delta=float(rng.uniform(0.02, 0.08)), rho_true=float(rng.uniform(0.3, 1.0)))
    return s


def S_true(spec, r, d0, pt, eta, phi):
    r, d0, pt, eta, phi = (np.asarray(x, float) for x in (r, d0, pt, eta, phi))
    S = np.ones(len(r))
    f = spec.get("f", 0)
    if f == 1:
        cut = (r >= spec["r0"]) if spec["kind"] == "r_step" else (d0 >= spec["d0"])
        S = 1 + spec["delta"] * cut
    elif f == 2:
        for (lo, hi), dl in zip(BANDS, spec["deltas"]):
            S = S + dl * ((r >= lo) & (r < hi))
    elif f == 3:
        if spec["kind"] == "saturation":
            g = np.where(r < 7.3, 1, np.where(r < 10.2, 2, 3))
            ag = spec["a"] * np.asarray(spec["c"])[g]
            S = 1 + ag * np.log(np.minimum(pt, spec["p0"]) / 2.0)
        else:
            l = np.log(pt / 2.0)
            S = 1 + spec["a"] * l + spec["c2"] * l ** 2
    elif f == 4:
        for b in spec["blocks"]:
            inb = (((phi - b["phi0"]) % (2 * np.pi)) < np.pi / 4) & (eta >= b["eta0"]) & (eta < b["eta0"] + 0.8) & \
                  (r >= b["r0"]) & (r < b["r0"] + b["dr"])
            S = S * np.where(inb, 1 - b["loss"], 1.0)
    elif f == 5:
        S = 1 - spec["delta"] * (r >= 7.3)
    return np.clip(S, SMIN, SMAX)


def signal_vars(J, X):
    """(r, d0, pt, eta, phi) of signal eval tracks per the rules: matched -> truth r, truth |d0|, truth vertex phi;
    unmatched -> r = 0, reco |dxy|, track phi; reco pT and eta for all."""
    mt = X.matched.to_numpy().astype(bool)
    gid = X.gid.to_numpy()
    bsx, bsy = J.bs_x.to_numpy()[gid], J.bs_y.to_numpy()[gid]
    vphi = np.arctan2(X.vy_true.to_numpy() - bsy, X.vx_true.to_numpy() - bsx)
    r = np.where(mt, np.nan_to_num(X.r.to_numpy()), 0.0)
    d0 = np.where(mt, np.abs(np.nan_to_num(X.dxy_true.to_numpy())), np.abs(X.dxy.to_numpy()))
    phi = np.where(mt, np.nan_to_num(vphi), X.phi.to_numpy())
    return dict(r=r, d0=d0, pt=X.pt.to_numpy(), eta=X.eta.to_numpy(), phi=phi)
