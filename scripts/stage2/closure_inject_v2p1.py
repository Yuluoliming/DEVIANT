"""Stage 2A v2.1 downstream closure (configs/stage2a_v2p1_rules.json 'mc_mc_closure.downstream', pre-registered).
Machinery unchanged from scripts/stage2/closure_inject.py: Stage 1B frozen LightGBM and ParT (read-only), mS = 40 eval jets,
rho = 0, keep iff U < 0.85 s with the same U for the reference (coupled), stored eps_B = 1e-3 / eps_S = 50% thresholds, 5 seeds.
For null, swap and injection closures, nominal and saturated interfaces:
  full, no_slopes (beta = 0), slopes_only (s = 1, no map, no density), raw_map, no_slopes_raw_map (D5); injection truth
  replica spread: full (nominal, saturated) and no_slopes (nominal) of every null and swap replica
  cov_total draws: 100 draws of (beta_1, binned vector) from N(nominal, joint cov_total) per closure and variant
  symmetric analysis: b = (null + swap) / 2 (closure-bias systematic), a = (null - swap) / 2 vs sigma_pred
  density preview on real data (v2.1 nominal density table: replica sd + sparse term)
python scripts/stage2/closure_inject_v2p1.py  ->  outputs/stage2/closure_inject_v2p1.json"""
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
import summarize_v2p1 as SU              # noqa: E402

RD = SU.RD
OUT = ROOT / "outputs" / "stage2" / "closure_inject_v2p1.json"
BASE = 0.85
NDRAW = 100
QK = ("lgbm_B", "lgbm_S", "part_B", "part_S")


def params(R, var="nom", mapkind="shrunk", density=True, slopes=True, s_table=True, vec=None):
    v = SU.VAR[var]
    f = R["fits"][v["fit"]]
    if vec is None:
        T, beta = IF.table_from(f["names"], f["x"], C1.D0E)
        beta[1] = R["iso"][v["iso"]]["beta1"]
    else:
        T, beta = IF.table_from(f["names"], vec[1:], C1.D0E)
        beta[1] = vec[0]
    if not slopes:
        beta = np.zeros(4)
    if not s_table:
        T = np.ones_like(T)
    m = None
    sp = R[v["sp"]]
    if mapkind == "shrunk":
        m = sp["m_shrunk"].copy()
    elif mapkind == "raw":
        m = np.sqrt(np.nan_to_num(np.maximum(sp["m_raw"] ** 2 - sp["m_statvar"], 0.0), nan=1.0))
    if m is not None:
        m[0] = 1.0
    dens = None
    if density:
        DR, err, nm, yM, _, _ = SV.dens(SU.view(R, var))
        dens = IF.density_table(DR, yM, nm, SV.gammas(DR, err, nm))
    return IF.V2Params(T=T, beta=beta, m=m, dens=dens, sat=(var == "sat"))


SCEN = dict(full=dict(), no_slopes=dict(slopes=False), slopes_only=dict(mapkind=None, density=False, s_table=False), raw_map=dict(mapkind="raw"),
            no_slopes_raw_map=dict(mapkind="raw", slopes=False))


def main():
    t0 = time.time()
    I1 = SH.Interface(s1b.rules())
    M = models()
    E = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
    thr = {m: dict(B=np.array([r["thr_B1e3"] for r in E["models"][m]["per_seed"]]), S=np.array([r["thr_S50"] for r in E["models"][m]["per_seed"]]))
           for m in ("lgbm", "part")}
    J, X, P = DS.load_sample("sig40_eval")
    TR = SH.Tracks(I1, J, X)
    w = J.w.to_numpy()
    r_true, pt, n = X.r.to_numpy(), X.pt.to_numpy(), X.n_dens.to_numpy().astype(float)
    keep0 = CO.keep(np.full(TR.n, BASE), 0.0, TR.group_keys, TR.track_keys)
    ok0, S0 = score(M, J, X, P, keep0)
    eps0 = {m: {wp: np.array([np.sum(w * (ok0 & (S0[m][k] > thr[m][wp][k]))) / np.sum(w) for k in range(5)]) for wp in ("B", "S")} for m in S0}

    def delta(s):
        keep = CO.keep(np.minimum(BASE * s, 1.0), 0.0, TR.group_keys, TR.track_keys)
        ok, Sc = score(M, J, X, P, keep)
        out = dict(clipped_fraction=float(np.mean(BASE * s > 1.0)), mean_s_minus_1_matched=float(np.mean(s[TR.matched] - 1)),
                   rms_s_minus_1_matched=float(np.sqrt(np.mean((s[TR.matched] - 1) ** 2))))
        for m in Sc:
            for wp in ("B", "S"):
                d = np.array([(np.sum(w * (ok & (Sc[m][k] > thr[m][wp][k]))) / np.sum(w) - eps0[m][wp][k]) / eps0[m][wp][k] for k in range(5)])
                out[f"{m}_{wp}"], out[f"{m}_{wp}_seed_sd"] = float(d.mean()), float(d.std(ddof=1))
        return out

    def st(prm):
        return IF.per_track_s(prm, TR, r_true, pt, n)
    res = dict(status="pre-registered (configs/stage2a_v2p1_rules.json)", jets=len(J), tracks=int(TR.n), baseline=BASE, eps_ref=eps0,
               scenarios={}, beta={}, replicas={}, draws={})
    Rall = {}
    for kind in ("null", "swap", "inj"):
        Rm = SU.load(kind)
        if 0 not in Rm:
            continue
        Rall[kind] = Rm
        R0 = Rm[0]
        for var in ("nom", "sat"):
            res["beta"][f"{kind}_{var}"] = params(R0, var).beta.tolist()
            for name, kw in SCEN.items():
                res["scenarios"][f"{kind}_{var}_{name}"] = delta(st(params(R0, var, **kw)))
                print(f"{time.time() - t0:6.0f}s {kind} {var} {name}: S50 lgbm {res['scenarios'][f'{kind}_{var}_{name}']['lgbm_S']:+.4f}", flush=True)
        if kind == "inj":
            d0t = np.abs(X.dxy_true.to_numpy())
            s_t = (1 + 0.05 * np.log(pt / 2.0)) * np.where((TR.gap == 3) & (d0t >= 2.0), 0.95, 1.0)
            res["scenarios"]["inj_truth"] = delta(s_t)
    # replica spreads and cov_total draws (null, swap)
    for kind in ("null", "swap"):
        if kind not in Rall:
            continue
        Rm = Rall[kind]
        bs = sorted(b for b in Rm if b > 0)
        rows = []
        for b in bs:
            row = dict(replica=b)
            for lab, var, kw in (("full_nom", "nom", {}), ("full_sat", "sat", {}), ("no_slopes_nom", "nom", dict(slopes=False))):
                d = delta(st(params(Rm[b], var, **kw)))
                row.update({f"{lab}_{k}": d[k] for k in QK})
            rows.append(row)
        res["replicas"][kind] = rows
        print(f"{time.time() - t0:6.0f}s {kind} replicas {len(rows)}", flush=True)
        for var in ("nom", "sat"):
            jb = SU.joint_block(Rm, bs, var)
            rng = np.random.default_rng(20261217 + (0 if kind == "null" else 1) * 10 + (0 if var == "nom" else 1))
            L = np.linalg.cholesky(jb["cov_total"] + 1e-12 * np.eye(len(jb["x"])))
            dr = []
            for _ in range(NDRAW):
                vec = jb["x"] + L @ rng.normal(size=len(jb["x"]))
                d = delta(st(params(Rm[0], var, vec=vec)))
                dr.append({k: d[k] for k in QK})
            res["draws"][f"{kind}_{var}"] = dict(n=NDRAW, sd={k: float(np.std([r[k] for r in dr], ddof=1)) for k in QK},
                                                 mean={k: float(np.mean([r[k] for r in dr])) for k in QK}, rows=dr)
            print(f"{time.time() - t0:6.0f}s {kind} {var} draws: sd lgbm_S {res['draws'][f'{kind}_{var}']['sd']['lgbm_S']:.4f}", flush=True)
    # symmetric analysis
    sym = {}
    if "null" in Rall and "swap" in Rall:
        def rsd(kind, lab, k):
            return float(np.std([r[f"{lab}_{k}"] for r in res["replicas"][kind]], ddof=1))
        for var in ("nom", "sat"):
            for name in SCEN:
                o = {}
                for k in QK:
                    dn, ds = res["scenarios"][f"null_{var}_{name}"][k], res["scenarios"][f"swap_{var}_{name}"][k]
                    o[k] = dict(null=dn, swap=ds, b=0.5 * (dn + ds), a=0.5 * (dn - ds))
                    lab = f"full_{var}" if name == "full" else ("no_slopes_nom" if (name == "no_slopes" and var == "nom") else None)
                    if lab:
                        o[k]["sd_b_conservative"] = 0.5 * float(np.hypot(rsd("null", lab, k), rsd("swap", lab, k)))
                        o[k]["replica_sd_null"], o[k]["replica_sd_swap"] = rsd("null", lab, k), rsd("swap", lab, k)
                    if name == "full":
                        sn, ss = res["draws"][f"null_{var}"]["sd"][k], res["draws"][f"swap_{var}"]["sd"][k]
                        sp = float(np.sqrt((sn ** 2 + ss ** 2) / 2))
                        o[k].update(sigma_pred=sp, z_a=o[k]["a"] / sp, a_ok=bool(abs(o[k]["a"] / sp) < 2), closure_bias_syst=abs(o[k]["b"]))
                sym[f"{var}_{name}"] = o
        res["symmetric"] = sym
        res["map_comparison_beta0"] = {k: dict(shrunk=dict(null=res["scenarios"]["null_nom_no_slopes"][k], swap=res["scenarios"]["swap_nom_no_slopes"][k],
                                                           sym=sym["nom_no_slopes"][k]["b"]),
                                               raw=dict(null=res["scenarios"]["null_nom_no_slopes_raw_map"][k],
                                                        swap=res["scenarios"]["swap_nom_no_slopes_raw_map"][k], sym=sym["nom_no_slopes_raw_map"][k]["b"]))
                                       for k in QK}
        res["map_tau"] = {kind: [float(np.sqrt(Rall[kind][0]["spatial"]["tau2"][g])) for g in (1, 2, 3)] for kind in ("null", "swap")}
    # density preview on real data (v2.1 nominal)
    Rmain = SU.load("main") if (RD / "main_000.pkl").exists() else {}
    if 0 in Rmain:
        T1, b0 = np.ones((4, 9, 3)), np.zeros(4)
        A = np.load(ROOT / "outputs" / "stage2" / "summary_v2p1_arrays.npz") if (ROOT / "outputs" / "stage2" / "summary_v2p1_arrays.npz").exists() else None
        sp = A["density_sparse_sd"] if A is not None else np.zeros(4)

        def dens_only(R, sparse_shift=None):
            DR, err, nmn, yM, _, _ = SV.dens(R)
            d = IF.density_table(DR, yM, nmn, SV.gammas(DR, err, nmn))
            s = IF.per_track_s(IF.V2Params(T=T1, beta=b0, m=None, dens=d), TR, r_true, pt, n)
            if sparse_shift is not None:
                s = s * np.where((n >= 12) & (TR.gap > 0), np.exp(sparse_shift[TR.gap]), 1.0)
            return np.where(TR.gap > 0, s, 1.0)
        cen = delta(dens_only(Rmain[0]))
        rows = [delta(dens_only(Rmain[b])) for b in sorted(Rmain)[1:51]]
        up, dn = delta(dens_only(Rmain[0], sp)), delta(dens_only(Rmain[0], -sp))
        res["density_v2p1"] = dict(central=cen, replica_sd={k: float(np.std([r[k] for r in rows], ddof=1)) for k in QK},
                                   sparse_half_diff={k: 0.5 * abs(up[k] - dn[k]) for k in QK}, n_replicas=len(rows))
        res["density_v2p1"]["total"] = {k: float(np.hypot(res["density_v2p1"]["replica_sd"][k], res["density_v2p1"]["sparse_half_diff"][k])) for k in QK}
        print(f"{time.time() - t0:6.0f}s density preview done", flush=True)
    res["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(SV.jd(res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
