"""Stage 2C downstream budget (configs/stage2c_rules.json 'downstream', frozen).

One process per (mass, variant): variant 4 = bounded p = 4 GeV main model, 'nom' = unbounded stress variant.  Every shift is the
5-seed mean of the relative Delta eps of the frozen joint taggers at the fixed Stage 2B thresholds (eps_B = 1e-3 'B', eps_S = 50%
'S'), coupled reference, rho = 0 unless stated, for the six signal views (all / c tau 10 / c tau 100, raw and mode-equal weights).
  central      b = 0 v2p2 fit, switch A at base 0.95 / 0.90 / 0.85 and switch B at 0.85 (also 0.95 / 0.90 for the extrapolation)
  bootstrap    replicas b = 1..200 propagated directly (each replica's own beta_1, binned vector, shrunk map and density table):
               A at the three bases, B at 0.85; per-replica linear (and quadratic) extrapolation to base 1.0
  split        b = 201..250 (data-only Poisson) and 251..300 (template-only Poisson): sd of Delta at 0.85 A
  items        abs scale (every track, +-0.023), rho envelope (b = 0 rho-grid refits), close pair, sparse density, sideband method
               shift, closure |b| (v2p2 null / swap), extra tracks |Delta| (Stage 2B task 4), saturation envelope (p = 4 only)
  regions      Stage 2B five regions per view (central, 0.85, A)
  p scan       (variant 4 only) Delta(p) for p in {3, 4, 5, 6, 8}: b = 0 and the replicas b = 1..50 of every p
python scripts/stage2c/budget2c.py --mass 40 --var 4  ->  outputs/stage2c/budget_m40_p4.json"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import ds2c                       # noqa: E402

DSB = ds2c.ds2b
import budget2b as B2             # noqa: E402
import summarize_v2 as SV         # noqa: E402
import paths2c as PP              # noqa: E402

RD = PP.RD
OUT = PP.OUT
QK = [f"{s}_{wp}" for s in DSB.JOINT for wp in ("B", "S")]
BASES = (0.95, 0.90, 0.85)
EPS_ABS = 0.023
RHO_GRID = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]
P_OTHER = (3, 5, 6, 8)
NREP = 200


def pick(d):
    """{view: {q: value}} from a Down2C.delta result."""
    return {v: {q: d[v][q] for q in QK} | {f"{q}_seed_sd": d[v][f"{q}_seed_sd"] for q in QK} for v in ds2c.VIEWS if v in d}


def arr(rows):
    """list of pick() dicts -> {view: {q: array}}"""
    return {v: {q: np.array([r[v][q] for r in rows]) for q in QK} for v in rows[0]}


def load(name):
    p = RD / f"{name}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def cp_ratio(R, v):
    nm = ds2c.vkey(v)
    return np.nan_to_num(SV.dr_ratio(dict(R, drnd=R[f"drnd_{nm}"])), nan=1.0)


def sparse_sd(R0, reps, v):
    nm = ds2c.vkey(v)
    view = lambda R: dict(R, drnd=R[f"drnd_{nm}"])   # noqa: E731
    _, _, _, yM0, _, _ = SV.dens(view(R0))
    DRr = np.array([SV.dens(view(R))[0] for R in reps])
    with np.errstate(invalid="ignore", divide="ignore"):
        lnsd = np.nanstd(np.log(DRr), axis=0, ddof=1)
    sp = np.zeros(4)
    for g in (1, 2, 3):
        i = [7, 8]
        ok = np.isfinite(lnsd[g, i]) & np.isfinite(yM0[g, i])
        sp[g] = 0.5 * float(np.sum(yM0[g, i][ok] * lnsd[g, i][ok]) / np.sum(yM0[g, i][ok])) if ok.any() else np.nan
    for g in (1, 2, 3):
        if not np.isfinite(sp[g]):
            sp[g] = float(np.nanmax(sp[1:]))
    return sp


def q3(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(x) for x in np.quantile(a, [0.16, 0.5, 0.84])] if len(a) else [np.nan] * 3


def extrap(d95, d90, d85):
    """linear least-squares in base through the three points and the exact quadratic, evaluated at base 1.0 (scalars or arrays)"""
    x = np.array(BASES)
    Y = np.vstack([np.atleast_1d(d95), np.atleast_1d(d90), np.atleast_1d(d85)]).astype(float)
    lin = np.array([np.polyval(np.polyfit(x, Y[:, i], 1), 1.0) for i in range(Y.shape[1])])
    quad = np.array([np.polyval(np.polyfit(x, Y[:, i], 2), 1.0) for i in range(Y.shape[1])])
    if np.ndim(d95) == 0:
        return float(lin[0]), float(quad[0])
    return lin, quad


def mc_stat_sd(D, s, nboot=200):
    """jet-bootstrap sd of the relative shift per view (pass flags fixed, Poisson(1) jet weights)."""
    keep0, keep1 = D.keepmask(np.ones(D.TR.n)), D.keepmask(s)
    ok0, S0 = DSB.score(D.M, D.J, D.X, D.P, keep0)
    ok1, S1 = DSB.score(D.M, D.J, D.X, D.P, keep1)
    rng = np.random.default_rng(31337 + D.mass)
    pw = rng.poisson(1.0, size=(nboot, len(D.J)))
    out = {}
    for vw, w in D.VW.items():
        out[vw] = {}
        for m in S0:
            for wp in ("B", "S"):
                p0 = np.array([ok0 & (S0[m][k] > D.thr[m][wp][k]) for k in range(5)]).astype(float)
                p1 = np.array([ok1 & (S1[m][k] > D.thr[m][wp][k]) for k in range(5)]).astype(float)
                W = pw * w[None, :]
                vals = np.mean((W @ p1.T - W @ p0.T) / (W @ p0.T), axis=1)
                out[vw][f"{m}_{wp}"] = float(np.std(vals, ddof=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=int, required=True)
    ap.add_argument("--var", default="4")
    ap.add_argument("--nrep", type=int, default=NREP)
    a = ap.parse_args()
    v = "nom" if a.var == "nom" else int(a.var)
    nm = ds2c.vkey(v)
    t0 = time.time()
    out_p = OUT / f"budget_m{a.mass}_{nm}.json"
    D = ds2c.Down2C(a.mass)
    res = dict(mass=a.mass, variant=nm, rules="configs/stage2c_rules.json downstream", jets=int(len(D.J)), tracks=int(D.TR.n),
               views={vw: float(np.sum(w > 0)) for vw, w in D.VW.items()}, central={}, boot={}, items={}, created=None)
    if "mode" in D.J:
        md, ctv = D.J["mode"].to_numpy(), D.J.ctau.to_numpy()
        res["mode_cells"] = {f"{m}_ct{int(c)}": dict(jets=int(np.sum((md == m) & (ctv == c))), weight=float(np.sum(D.w[(md == m) & (ctv == c)])))
                             for m, c in sorted({(m, c) for m, c in zip(md, ctv)})}

    def log(msg):
        print(f"{time.time() - t0:6.0f}s m{a.mass} {nm} {msg}", flush=True)

    def dlt(prm, base, rho=0.0, grouping="cell", s_mult=None):
        D.base = base
        s = D.st(prm)
        if s_mult is not None:
            s = s * s_mult
        return pick(D.delta(s, rho, grouping))
    R0 = load("main_000")
    assert R0 is not None and nm in R0["fits"], "main_000 missing"
    prm0 = {sw: ds2c.params_from(R0, v, sw) for sw in ("A", "B")}
    s_c = D.st(prm0["A"])
    res["clipped_fraction_085"] = float(np.mean(0.85 * s_c > 1.0))
    for base in BASES:
        for sw in ("A", "B"):
            res["central"][f"{sw}_{base}"] = dlt(prm0[sw], base)
    log("central done: A 0.85 all lgbm_B %+.4f part_B %+.4f" % (res["central"]["A_0.85"]["all"]["lgbm_joint_B"], res["central"]["A_0.85"]["all"]["part_joint_B"]))
    # ---------------- bootstrap
    reps = []
    for b in range(1, a.nrep + 1):
        R = load(f"main_{b:03d}")
        if R is None or nm not in R["fits"]:
            continue
        reps.append(R)
    res["n_rep"] = len(reps)
    rows = {f"A_{bs}": [] for bs in BASES} | {"B_0.85": []}
    for i, R in enumerate(reps):
        for sw in ("A", "B"):
            pr = ds2c.params_from(R, v, sw)
            for bs in (BASES if sw == "A" else (0.85,)):
                rows[f"{sw}_{bs}"].append(dlt(pr, bs))
        if i % 20 == 0:
            log(f"replica {i}")
    BA = {k: arr(r) for k, r in rows.items()}
    for k, A_ in BA.items():
        res["boot"][k] = {vw: {q: dict(q16_50_84=q3(A_[vw][q]), mean=float(np.nanmean(A_[vw][q])), sd=float(np.nanstd(A_[vw][q], ddof=1)),
                                       values=A_[vw][q].tolist()) for q in QK} for vw in A_}
    # extrapolation to base 1.0 (central and per replica)
    ex = {}
    for vw in ds2c.VIEWS:
        ex[vw] = {}
        for q in QK:
            c = [res["central"][f"A_{bs}"][vw][q] for bs in BASES]
            lin, quad = extrap(*c)
            rl, rq = extrap(*[BA[f"A_{bs}"][vw][q] for bs in BASES])
            cB = [res["central"][f"B_{bs}"][vw][q] for bs in BASES]
            linB, quadB = extrap(*cB)
            ex[vw][q] = dict(linear=float(lin), quadratic=float(quad), linear_boot_q16_50_84=q3(rl), quadratic_boot_q16_50_84=q3(rq),
                             B_linear=float(linB), B_quadratic=float(quadB))
    res["extrapolated_1p0"] = ex
    log("bootstrap done")
    # ---------------- data-only / template-only split (0.85, A)
    split = {}
    for tag, rng_ in (("data_only", range(201, 251)), ("template_only", range(251, 301))):
        rr = [load(f"main_{b:03d}") for b in rng_]
        rr = [R for R in rr if R is not None and nm in R["fits"]]
        if not rr:
            continue
        A_ = arr([dlt(ds2c.params_from(R, v, "A"), 0.85) for R in rr])
        split[tag] = {vw: {q: dict(sd=float(np.std(A_[vw][q], ddof=1)), q16_50_84=q3(A_[vw][q])) for q in QK} for vw in A_}
        split[tag]["n"] = len(rr)
        split[tag]["beta1_sd"] = float(np.std([R["iso"][nm]["beta1"] for R in rr], ddof=1))
    res["split"] = split
    log("split done")
    # ---------------- items outside the bootstrap, per base (A) and at 0.85 (B)
    cpR = cp_ratio(R0, v)
    R_cp = np.where(D.TR.cp_bin >= 0, cpR[D.TR.gap, np.maximum(D.TR.cp_bin, 0)], 1.0)
    R_cp = np.where(D.TR.gap > 0, R_cp, 1.0)
    sp = sparse_sd(R0, reps, v)
    res["sparse_sd"] = sp.tolist()
    hi = (D.n >= 12) & (D.TR.gap > 0)
    fu = np.where(hi, np.exp(sp[D.TR.gap]), 1.0)
    clo = {k: load(f"{k}_000") for k in ("null", "swap")}
    clo_reps = {k: [load(f"{k}_{b:03d}") for b in range(1, 41)] for k in ("null", "swap")}
    E4 = json.loads((ROOT / "outputs" / "stage2b" / "extra_tracks.json").read_text(encoding="utf-8"))
    t4 = E4["samples"][f"sig{a.mass}_eval"]["summary"]["primary"]
    res["extra_tracks_signed"] = dict(values={q: t4[q] for q in QK}, injected_per_jet=t4.get("injected_per_jet"),
                                      note="Stage 2B task 4 (no new injection), all jets only: the Stage 2B injected tables were not stored, so "
                                           "no per c tau re-evaluation; the |mean| enters every view's total. Isolated-muon cones (rel. iso < 0.25) "
                                           "select low-density environments: the measured rate excess is a lower bound.")
    items_all = {}
    for sw in ("A", "B"):
        for base in (BASES if sw == "A" else (0.85,)):
            key = f"{sw}_{base}"
            cen = res["central"][key]
            it = {}
            pr = prm0[sw]
            up = dlt(ds2c.I2C.V2cParams(**{**pr.__dict__, "eps_abs": EPS_ABS}), base)
            dn = dlt(ds2c.I2C.V2cParams(**{**pr.__dict__, "eps_abs": -EPS_ABS}), base)
            it["abs_scale"] = {vw: {q: 0.5 * abs(up[vw][q] - dn[vw][q]) for q in QK} for vw in cen}
            rr = {}
            for rho in RHO_GRID:
                rr[str(rho)] = dlt(ds2c.params_from(R0, v, sw, fit=f"{nm}_rho{rho}"), base, rho, "cell") if f"{nm}_rho{rho}" in R0["fits"] else None
            if all(x is not None for x in rr.values()):
                it["rho_envelope"] = {vw: {q: float(max(abs(rr[str(r)][vw][q] - rr["0.0"][vw][q]) for r in RHO_GRID[1:])) for q in QK} for vw in cen}
                res.setdefault("rho_grid", {})[key] = rr
            dA = dlt(pr, base, s_mult=np.where(D.TR.cp_soft, R_cp, 1.0))
            dB = dlt(pr, base, s_mult=np.sqrt(R_cp))
            it["close_pair"] = {vw: {q: float(max(abs(dA[vw][q] - cen[vw][q]), abs(dB[vw][q] - cen[vw][q]))) for q in QK} for vw in cen}
            du, dd = dlt(pr, base, s_mult=fu), dlt(pr, base, s_mult=1 / fu)
            it["sparse_density"] = {vw: {q: 0.5 * abs(du[vw][q] - dd[vw][q]) for q in QK} for vw in cen}
            if f"{nm}_sb" in R0["fits"]:
                dsb = dlt(ds2c.params_from(R0, v, sw, fit=f"{nm}_sb", iso=f"{nm}_sb"), base)
                it["sideband_shift"] = {vw: {q: abs(dsb[vw][q] - cen[vw][q]) for q in QK} for vw in cen}
                res.setdefault("sideband_signed", {})[key] = {vw: {q: dsb[vw][q] - cen[vw][q] for q in QK} for vw in cen}
            if clo["null"] is not None and clo["swap"] is not None:
                cn = dlt(ds2c.params_from(clo["null"], v, sw), base)
                cs = dlt(ds2c.params_from(clo["swap"], v, sw), base)
                it["closure_bias"] = {vw: {q: abs(0.5 * (cn[vw][q] + cs[vw][q])) for q in QK} for vw in cen}
                res.setdefault("closure", {})[key] = dict(null=cn, swap=cs)
                if key == "A_0.85":
                    cr = {}
                    for k in ("null", "swap"):
                        ok = [R for R in clo_reps[k] if R is not None and nm in R["fits"]]
                        if ok:
                            cr[k] = arr([dlt(ds2c.params_from(R, v, sw), base) for R in ok])
                    if len(cr) == 2:
                        n_ = min(len(cr["null"]["all"][QK[0]]), len(cr["swap"]["all"][QK[0]]))
                        res["closure_replica_sd"] = {vw: {q: dict(null=float(np.std(cr["null"][vw][q], ddof=1)), swap=float(np.std(cr["swap"][vw][q], ddof=1)),
                                                                  mean_of_two_sd=float(np.std(0.5 * (cr["null"][vw][q][:n_] + cr["swap"][vw][q][:n_]), ddof=1)))
                                                         for q in QK} for vw in cen}
            it["extra_tracks"] = {vw: {q: abs(t4[q]["mean"]) for q in QK} for vw in cen}
            if v == 4:
                dp = {}
                for p in P_OTHER:
                    if f"p{p}" in R0["fits"]:
                        dp[p] = dlt(ds2c.params_from(R0, p, sw), base)
                if dp:
                    it["saturation_envelope"] = {vw: {q: float(max(abs(dp[p][vw][q] - cen[vw][q]) for p in dp)) for q in QK} for vw in cen}
                    res.setdefault("p_scan_central", {})[key] = {str(p): dp[p] for p in dp} | {"4": cen}
            items_all[key] = it
            log(f"items {key} done")
    res["items"] = items_all
    # ---------------- totals (asymmetric) per key / view / q
    tot = {}
    for key, it in items_all.items():
        tot[key] = {}
        bk = key if key in res["boot"] else None
        for vw in ds2c.VIEWS:
            tot[key][vw] = {}
            for q in QK:
                c = res["central"][key][vw][q]
                if bk:
                    lo, _, hi = res["boot"][bk][vw][q]["q16_50_84"]
                    up_b, dn_b = max(hi - c, 0.0), max(c - lo, 0.0)
                else:
                    up_b = dn_b = np.nan
                sq = float(np.sqrt(sum(it[k][vw][q] ** 2 for k in it)))
                tot[key][vw][q] = dict(central=c, boot_up=up_b, boot_down=dn_b, items_quad=sq,
                                       total_up=float(np.hypot(up_b, sq)), total_down=float(np.hypot(dn_b, sq)),
                                       compatible_with_zero=bool((c - np.hypot(dn_b, sq) <= 0) and (c + np.hypot(up_b, sq) >= 0)))
    res["totals"] = tot
    # ---------------- B - A (r < 4.4 cm slope assumption line), 0.85
    res["switch_B_minus_A"] = {vw: {q: res["central"]["B_0.85"][vw][q] - res["central"]["A_0.85"][vw][q] for q in QK} for vw in ds2c.VIEWS}
    # ---------------- MC statistics of the shift (jet bootstrap), 0.85 A
    D.base = 0.85
    res["mc_stat_sd"] = mc_stat_sd(D, s_c)
    log("mc stat done")
    # ---------------- p scan with replicas (variant 4)
    if v == 4:
        scan = {}
        for p in (3, 4, 5, 6, 8):
            rr = [load(f"main_{b:03d}") for b in range(1, 51)]
            rr = [R for R in rr if R is not None and f"p{p}" in R["fits"]]
            A_ = arr([dlt(ds2c.params_from(R, p, "A"), 0.85) for R in rr]) if rr else None
            c = dlt(ds2c.params_from(R0, p, "A"), 0.85)
            scan[str(p)] = dict(central=c, n=len(rr), beta1=[R0["iso"][f"p{p}"]["beta1"], R0["iso"][f"p{p}"]["beta1_err"]],
                                boot={vw: {q: q3(A_[vw][q]) for q in QK} for vw in A_} if A_ else None)
            log(f"p scan {p}")
        res["p_scan"] = scan
    # ---------------- regions (0.85, A)
    D.base = 0.85
    reg = B2.regions(D)
    w = D.w
    tw = w[D.X.gid.to_numpy()]
    mt = D.TR.matched
    col = {}
    for k, rn in B2.RNAMES.items():
        sel = reg == k
        dk = pick(D.delta(np.where(sel, s_c, 1.0)))
        ds = pick(D.delta(np.where(sel, 0.99, 1.0)))
        shares = {}
        for vw, wv in D.VW.items():
            twv = wv[D.X.gid.to_numpy()]
            shares[vw] = dict(matched=(float(np.sum(twv[sel & mt]) / np.sum(twv[mt])) if k else None), all=float(np.sum(twv[sel]) / np.sum(twv)))
        col[rn] = dict(share_matched_tracks=(float(np.sum(tw[sel & mt]) / np.sum(tw[mt])) if k else None),
                       share_all_tracks=float(np.sum(tw[sel]) / np.sum(tw)), shares_by_view=shares, shift=dk, sens_1pct=ds)
    res["regions"] = col
    log("regions done")
    res["seconds"] = time.time() - t0
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, default=float), encoding="utf-8")
    log(f"written {out_p.name}")


if __name__ == "__main__":
    main()
