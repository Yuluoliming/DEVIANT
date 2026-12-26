"""Stage 2A downstream residuals with the Stage 1B frozen taggers (read-only; configs/stage2a_rules.json
'mc_mc_closure.downstream_residual' and 'local_density.preview').
mS = 40 signal eval jets; keep iff U < 0.85 s (rho = 0), reference keep iff U < 0.85 with the same U; thresholds = the
stored Stage 1B eps_B = 1e-3 and eps_S = 50% thresholds; relative Delta eps_S, 5 seeds per model.
  null closure: interface fitted on MC third 1 vs third 0 (truth S = 1): full v2 (shrunk map + density), no map, no
                density, neither, raw map (Stage 1A sqrt(m^2 - var) recipe); 'full' for every closure replica (spread)
  inj closure:  recovered interface vs the injected truth S_inj
  density preview (real data): v1 gamma +- 1 sigma vs v2 density table (replica spread + sparse term), density factor only
python scripts/stage2/closure_inject.py  ->  outputs/stage2/closure_inject.json"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))
from deviant import calib as C1          # noqa: E402
from deviant import copula as CO         # noqa: E402
from deviant import iface2 as IF         # noqa: E402
from deviant import s1b                  # noqa: E402
from deviant import shift as SH          # noqa: E402
import s1b_data as DS                    # noqa: E402
from s1b_eval import models, score       # noqa: E402
import summarize_v2 as SV                # noqa: E402

RD = ROOT / "outputs" / "stage2" / "replicas_v2"
OUT = ROOT / "outputs" / "stage2" / "closure_inject.json"
BASE = 0.85


def params(R, mapkind="shrunk", density=True):
    f = R["fits"]["binned"]
    T, beta = IF.table_from(f["names"], f["x"], C1.D0E)
    beta[1] = R["iso"]["fit"]["beta1"]
    m = None
    if mapkind == "shrunk":
        m = R["spatial"]["m_shrunk"].copy()
    elif mapkind == "raw":
        sp = R["spatial"]
        m = np.sqrt(np.nan_to_num(np.maximum(sp["m_raw"] ** 2 - sp["m_statvar"], 0.0), nan=1.0))
    if m is not None:
        m[0] = 1.0
    dens = None
    if density:
        DR, err, nm, yM, _, _ = SV.dens(R)
        dens = IF.density_table(DR, yM, nm, SV.gammas(DR, err, nm))
    return IF.V2Params(T=T, beta=beta, m=m, dens=dens)


def main():
    t0 = time.time()
    I1 = SH.Interface(s1b.rules())          # v1 interface: geometry only (edges, run shares, H3), no v1 SF used
    M = models()
    E = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
    thr = {m: dict(B=np.array([r["thr_B1e3"] for r in E["models"][m]["per_seed"]]), S=np.array([r["thr_S50"] for r in E["models"][m]["per_seed"]]))
           for m in ("lgbm", "part")}
    J, X, P = DS.load_sample("sig40_eval")
    TR = SH.Tracks(I1, J, X)
    w = J.w.to_numpy()
    r_true, pt, n = X.r.to_numpy(), X.pt.to_numpy(), X.n_dens.to_numpy().astype(float)
    keep0 = CO.keep(np.full(TR.n, BASE), 0.0, TR.group_keys, TR.track_keys)       # same U as every scenario (rho = 0): coupled
    ok0, S0 = score(M, J, X, P, keep0)
    p0 = {m: {wp: [(ok0 & (S0[m][k] > thr[m][wp][k])).astype(float) for k in range(5)] for wp in ("B", "S")} for m in S0}
    eps0 = {m: {wp: np.array([np.sum(w * p) / np.sum(w) for p in p0[m][wp]]) for wp in ("B", "S")} for m in S0}

    def delta(s):
        keep = CO.keep(np.minimum(BASE * s, 1.0), 0.0, TR.group_keys, TR.track_keys)
        ok, Sc = score(M, J, X, P, keep)
        out = dict(clipped_fraction=float(np.mean(BASE * s > 1.0)), clipped_matched=float(np.mean((BASE * s > 1.0)[TR.matched])))
        for m in Sc:
            for wp in ("B", "S"):
                d = np.array([(np.sum(w * (ok & (Sc[m][k] > thr[m][wp][k]))) / np.sum(w) - eps0[m][wp][k]) / eps0[m][wp][k] for k in range(5)])
                out[f"{m}_{wp}"] = float(d.mean())
                out[f"{m}_{wp}_seed_sd"] = float(d.std(ddof=1))
        return out
    res = dict(jets=len(J), tracks=int(TR.n), baseline=BASE, eps_ref=eps0, scenarios={})

    def track_stats(s):
        mt = TR.matched
        return dict(mean_s_minus_1_matched=float(np.mean(s[mt] - 1)), rms_s_minus_1_matched=float(np.sqrt(np.mean((s[mt] - 1) ** 2))))
    for kind in ("null", "inj"):
        p = RD / f"{kind}_000.pkl"
        if not p.exists():
            continue
        R0 = pickle.loads(p.read_bytes())
        variants = dict(full=("shrunk", True), no_map=(None, True), no_density=("shrunk", False), neither=(None, False), raw_map=("raw", True),
                        raw_map_no_density=("raw", False))
        for name, (mk, dn) in variants.items():
            s = IF.per_track_s(params(R0, mk, dn), TR, r_true, pt, n)
            res["scenarios"][f"{kind}_{name}"] = dict(delta(s), **track_stats(s))
            print(f"{time.time() - t0:6.0f}s {kind} {name}: {res['scenarios'][f'{kind}_{name}']['lgbm_B']:+.4f} {res['scenarios'][f'{kind}_{name}']['part_B']:+.4f}", flush=True)
        if kind == "inj":
            d0t = np.abs(X.dxy_true.to_numpy())
            st = (1 + 0.05 * np.log(pt / 2.0)) * np.where((TR.gap == 3) & (d0t >= 2.0), 0.95, 1.0)
            res["scenarios"]["inj_truth"] = dict(delta(st), **track_stats(st))
        reps = sorted(RD.glob(f"{kind}_*.pkl"))[1:21]          # spread from the first 20 closure replicas
        if kind == "null" and reps:
            rows = []
            for f in reps:
                R = pickle.loads(f.read_bytes())
                for mk in ("shrunk", "raw"):
                    s = IF.per_track_s(params(R, mk, True), TR, r_true, pt, n)
                    rows.append(dict(replica=R["replica"], map=mk, **delta(s)))
            res["null_replicas"] = rows
            print(f"{time.time() - t0:6.0f}s null replicas: {len(rows)}", flush=True)
    # density preview on real data (density factor only, everything else 1)
    pm = RD / "main_000.pkl"
    if pm.exists():
        Iv1 = I1.J["local_density"]["per_gap"]
        dv = {}
        for sgn in (-1, 1):
            gam = np.array([0.0] + [Iv1[str(g)]["gamma"] + sgn * Iv1[str(g)]["gamma_sd"] for g in (1, 2, 3)])
            nm = np.array([0.0] + [Iv1[str(g)]["n_mean_gap"] for g in (1, 2, 3)])
            s = np.where(TR.gap > 0, np.exp(gam[TR.gap] * (n - nm[TR.gap]) / 2), 1.0)
            dv[sgn] = delta(s)
        gam = np.array([0.0] + [Iv1[str(g)]["gamma"] for g in (1, 2, 3)])
        nm = np.array([0.0] + [Iv1[str(g)]["n_mean_gap"] for g in (1, 2, 3)])
        dv[0] = delta(np.where(TR.gap > 0, np.exp(gam[TR.gap] * (n - nm[TR.gap]) / 2), 1.0))
        res["density_v1"] = dict(central=dv[0], plus=dv[1], minus=dv[-1],
                                 half_diff={k: 0.5 * abs(dv[1][k] - dv[-1][k]) for k in dv[1] if k.endswith(("_B", "_S"))})
        Rm0 = pickle.loads(pm.read_bytes())
        T, beta = np.ones((4, 9, 3)), np.zeros(4)

        def dens_only(R, sparse_shift=None):
            DR, err, nmn, yM, _, _ = SV.dens(R)
            d = IF.density_table(DR, yM, nmn, SV.gammas(DR, err, nmn))
            if sparse_shift is not None:
                d["gamma"] = d["gamma"].copy()
            s = IF.per_track_s(IF.V2Params(T=T, beta=beta, m=None, dens=d), TR, r_true, pt, n)
            if sparse_shift is not None:
                s = s * np.where((n >= 12) & (TR.gap > 0), np.exp(sparse_shift[TR.gap]), 1.0)
            return np.where(TR.gap > 0, s, 1.0)
        cen = delta(dens_only(Rm0))
        reps = sorted(RD.glob("main_*.pkl"))[1:51]
        rows = [delta(dens_only(pickle.loads(f.read_bytes()))) for f in reps]
        A = np.load(ROOT / "outputs" / "stage2" / "summary_v2_arrays.npz") if (ROOT / "outputs" / "stage2" / "summary_v2_arrays.npz").exists() else None
        sp = A["density_sparse_sd"] if A is not None else np.zeros(4)
        up = delta(dens_only(Rm0, sparse_shift=sp))
        dn = delta(dens_only(Rm0, sparse_shift=-sp))
        keys = [k for k in cen if k.endswith(("_B", "_S"))]
        res["density_v2"] = dict(central=cen, replica_sd={k: float(np.std([r[k] for r in rows], ddof=1)) for k in keys},
                                 sparse_half_diff={k: 0.5 * abs(up[k] - dn[k]) for k in keys}, n_replicas=len(rows))
        res["density_v2"]["total"] = {k: float(np.hypot(res["density_v2"]["replica_sd"][k], res["density_v2"]["sparse_half_diff"][k])) for k in keys}
        print(f"{time.time() - t0:6.0f}s density preview done", flush=True)
    res["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(SV.jd(res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
