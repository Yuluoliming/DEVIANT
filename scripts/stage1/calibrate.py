"""Stage 1A K_S0 calibration: one function computes everything for one bootstrap replica (replica 0 = nominal), so the
bootstrap spread carries data, MC, normalisation and tail-template statistics and the vertex-term prior together.

kinds:  main   all golden-masked DoubleMuon events vs LO sf_denom, legs pT > 1 GeV: binned / pT-binned / ramp SF fits,
               spatial map joint fit, close-pair dR, local density, 18 holdout tasks (odd calibrate, even test)
        z      the same SF fits on Z -> mu mu events only (cross-check)
        sel07  legs pT > 0.7 GeV, SF fits only (ramp-crossing check)
python scripts/stage1/calibrate.py --kind main --replicas 0-200 --procs 20  ->  outputs/stage1/replicas/<kind>_<b>.pkl"""
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C   # noqa: E402
from deviant import pu as PU   # noqa: E402
from deviant.frozen import load_frozen   # noqa: E402

OUTD = ROOT / "outputs" / "stage1" / "replicas"
TASKS = [(g, b, e) for g in (1, 2, 3) for b in C.RULES["holdout_tasks"]["boundaries"][str(g)] for e in range(C.NE)]
CTX = {}


# ------------------------------------------------------------------------------------------------ setup (once per process)
def setup(kind):
    if CTX.get("kind") == kind:
        return CTX
    CTX.clear()
    tag = "sel07" if kind == "sel07" else "sel10"
    D = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
    D = C.prep(D[D.golden], tag)
    M = C.prep(pd.read_parquet(ROOT / "data" / "stage1" / "ks_mc.parquet"), tag)
    assert (M.third == 0).all()
    if kind == "z":
        D, M = D[D.z_pass].copy(), M[M.z_pass].copy()
    rule = load_frozen(ROOT / "configs" / "pu_reweight_rule_stage1.json")
    tab = load_frozen(ROOT / "configs" / "pu_table_stage1_lo.json")
    M["wpu"] = M.weight.to_numpy() * PU.apply(M.ngoodpv.to_numpy(), tab, rule)
    D, M = D.reset_index(drop=True), M.reset_index(drop=True)
    X = dict(kind=kind, tag=tag, D=D, M=M)
    kD, kM = C.main_cell(D), C.main_cell(M)
    par = D.parity.to_numpy()
    X["G4"] = dict(all=C.Groups(kD), mc=C.Groups(kM), odd=C.Groups(np.where(par == 1, kD, -1)))
    X["P4"] = C.PairSet(M, kM)
    if kind == "main":
        k3D = D.gap.to_numpy() * 1000 + D.dba.to_numpy() * 100 + D.eba.to_numpy() * 10 + 9
        k3M = M.gap.to_numpy() * 1000 + M.dba.to_numpy() * 100 + M.eba.to_numpy() * 10 + 9
        X["G3"] = dict(odd=C.Groups(np.where(par == 1, k3D, -1)), even=C.Groups(np.where(par == 0, k3D, -1)), mc=C.Groups(k3M))
        X["P3"] = C.PairSet(M, k3M)
        # holdout test regions: task id
        tD, tM = np.full(len(D), -1), np.full(len(M), -1)
        for t, (g, (lo, hi), e) in enumerate(TASKS):
            tD[(D.gap == g) & (D.eba == e) & (D.d0a >= lo) & (D.d0a < hi) & (D.parity == 0)] = t
            tM[(M.gap == g) & (M.eba == e) & (M.d0a >= lo) & (M.d0a < hi)] = t
        X["GT"] = dict(even=C.Groups(tD), mc=C.Groups(tM))
        X["PT"] = C.PairSet(M, tM)
        # spatial cells
        sD = D.gap.to_numpy() * 1000 + (D.seta.to_numpy() * C.NPHI + D.sphi.to_numpy()) * 4 + D.srun.to_numpy()
        sM = M.gap.to_numpy() * 1000 + (M.seta.to_numpy() * C.NPHI + M.sphi.to_numpy())
        X["GS"] = dict(data=C.Groups(sD), mc=C.Groups(sM), refrun=C.Groups(np.where(D.ref.to_numpy(), D.srun.to_numpy(), -1)))
        X["PS"] = C.PairSet(M, sM)
        # close-pair dR and local density
        X["GR"] = dict(data=C.Groups(D.gap.to_numpy() * 1000 + D.drb.to_numpy()), mc=C.Groups(M.gap.to_numpy() * 1000 + M.drb.to_numpy()))
        X["PR"] = C.PairSet(M, M.gap.to_numpy() * 1000 + M.drb.to_numpy())
        # reference-region candidates: own key 9000 + n (they are also in gap 1 of the per-gap set)
        X["GN"] = dict(data=C.Groups(D.gap.to_numpy() * 1000 + D.ndb.to_numpy()), mc=C.Groups(M.gap.to_numpy() * 1000 + M.ndb.to_numpy()),
                       dref=C.Groups(np.where(D.ref.to_numpy(), 9000 + D.ndb.to_numpy(), -1)),
                       mref=C.Groups(np.where(M.ref.to_numpy(), 9000 + M.ndb.to_numpy(), -1)))
        X["PN"] = C.PairSet(M, M.gap.to_numpy() * 1000 + M.ndb.to_numpy())
        X["PNref"] = C.PairSet(M, np.where(M.ref.to_numpy(), 9000 + M.ndb.to_numpy(), -1))
        X["ndens_mean"] = {}
        ev = []
        man = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
        from deviant.lumimask import LumiMask
        LM = LumiMask()
        import zlib
        for f in man["files"]:
            if f["dataset"] in ("data_G", "data_H"):
                e = pd.read_parquet(ROOT / f["out"] / "events.parquet", columns=["ev", "run", "lumi", "event"])
                e = e[LM.mask(e.run.to_numpy(), e.lumi.to_numpy())]
                e["fcode"] = np.uint64(zlib.crc32(f"{f['dataset']}__{Path(f['out']).name}".encode()))
                ev.append(e)
        E = pd.concat(ev, ignore_index=True)
        X["EV"] = dict(fcode=E.fcode.to_numpy().astype(np.uint64), ev=E.ev.to_numpy(), parity=(E.event.to_numpy() % 2).astype(np.int8))
    CTX.update(X)
    return CTX


# ------------------------------------------------------------------------------------------------ helpers
def yd(X, gset, name, w, tails, kpar, weighted, sample="D", by_pt=True):
    S = X[sample]
    G = X[gset][name]
    if by_pt:
        return G.keys, C.yields(S, G, w, tails, kpar, weighted, lambda k: k // 1000, lambda k: k % 10 if k % 10 != 9 else -1)
    return G.keys, C.yields(S, G, w, tails, kpar, weighted, lambda k: max(1, (k // 1000) % 10) if k < 9000 else 1, None)


def align(kd, yd_, km, ym):
    """common keys of data and MC yield tables."""
    pos = {int(k): i for i, k in enumerate(km)}
    keys = [int(k) for k in kd if int(k) in pos]
    a = np.array([yd_[np.searchsorted(kd, k)] for k in keys])
    b = np.array([ym[pos[k]] for k in keys])
    return np.array(keys, np.int64), a.reshape(-1, 5), b.reshape(-1, 5)


def nu_of(P, keys, wm, N):
    idx = P.remap(keys)
    w, w0 = P.weights(wm, N)
    ok = idx >= 0
    num = np.bincount(idx[ok], weights=w[ok], minlength=len(keys))
    den = np.bincount(idx[ok], weights=w0[ok], minlength=len(keys))
    with np.errstate(invalid="ignore", divide="ignore"):
        nu = num / den
    # normalisation error per cell: sum_b f_b^2 sigma_Nb^2 (bins independent)
    var = np.zeros(len(keys))
    for b in range(C.NKB):
        fb = np.bincount(idx[ok], weights=(w0 * (P.kb == b))[ok], minlength=len(keys))
        with np.errstate(invalid="ignore", divide="ignore"):
            var += (fb / den) ** 2 * N[b, 1] ** 2
    return nu, np.sqrt(var), idx, w


def ratio_obs(yDa, yMa, nu, col_y=0, col_e=1):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = yDa[:, col_y] / (yMa[:, col_y] * nu)
        if col_y == 0:
            e = np.abs(r) * np.hypot(yDa[:, col_e] / yDa[:, col_y], yMa[:, col_e] / yMa[:, col_y])
        else:
            e = np.abs(r) * np.hypot(yDa[:, 3] / yDa[:, 2], yMa[:, 3] / yMa[:, 2])
    use = (yDa[:, col_y] >= 30) & (yMa[:, col_y] >= 30) & np.isfinite(e) & (e > 0) & (e / np.abs(r) < 0.5)
    return r, e, use


def band_of_seta(seta):
    return np.array([2, 1, 0, 0, 1, 2])[seta]


# ------------------------------------------------------------------------------------------------ one replica
def replica(b, kind, extras=True):
    X = setup(kind)
    t0 = time.time()
    D, M = X["D"], X["M"]
    wd = C.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), b, 1)
    wm = M.wpu.to_numpy() * C.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), b, 2)
    weighted = b > 0
    rng = np.random.default_rng(10_000 + b)
    G = np.ones(4)
    if b > 0:
        G[2], G[3] = 1 + rng.normal() * C.SIG_GREL[2], 1 + rng.normal() * C.SIG_GREL[3]
    R = dict(replica=b, kind=kind, G=G.copy())
    tails = C.tails_from(M, wm)
    kpd, kpm = C.parent_k(D, wd, tails, weighted), C.parent_k(M, wm, tails, True)
    N = C.normalisation(D, M, wd, wm, tails, kpd, kpm, weighted)
    R.update(tails=tails, kpar_d=kpd, kpar_m=kpm, N=N)
    # ---------------------------------------------------------------- main cells
    kd_, yDall = yd(X, "G4", "all", wd, tails, kpd, weighted)
    km_, yM = yd(X, "G4", "mc", wm, tails, kpm, True, sample="M")
    keys, yDa, yMa = align(kd_, yDall, km_, yM)
    P = X["P4"]
    nu, snu, idx, w = nu_of(P, keys, wm, N)
    r, e, use = ratio_obs(yDa, yMa, nu)
    rs, es, uses = ratio_obs(yDa, yMa, nu, col_y=2)
    R["cells"] = dict(keys=keys, yD=yDa, yM=yMa, nu=nu, snu=snu, r=r, e=e, use=use, r_sb=rs, e_sb=es, use_sb=uses)
    models = dict(binned=C.BinnedModel(), ptbinned=C.BinnedModel(pt_binned=True), ramp=C.RampModel())
    fits = {}
    for name, mdl in models.items():
        fits[name] = C.fit_cells(mdl, P, w, idx, r, e, use, G=G)
        if b == 0:
            fits[name + "_sb"] = C.fit_cells(mdl, P, w, idx, rs, es, uses, G=G)
    R["fits"] = fits
    R["model_names"] = {k: v.names() for k, v in models.items()}
    if kind != "main" or not extras:
        R["seconds"] = time.time() - t0
        return R
    # ---------------------------------------------------------------- spatial map, joint with S (two alternations)
    Rsp = {}
    kr, yrr = yd(X, "GS", "refrun", wd, tails, kpd, weighted, by_pt=False)
    share_run = np.zeros(4)
    share_run[kr.astype(int)] = yrr[:, 0] / np.nansum(yrr[:, 0])
    Rsp["share_run"] = share_run
    ksd, ysd = yd(X, "GS", "data", wd, tails, kpd, weighted, by_pt=False)
    ksm, ysm = yd(X, "GS", "mc", wm, tails, kpm, True, sample="M", by_pt=False)
    PS = X["PS"]
    for it in range(2):
        mmap = np.full((4, C.NSC), np.nan)
        mvar = np.zeros((4, C.NSC))
        sx = fits["binned"]["x"]
        for g in (1, 2, 3):
            cm = np.array([k for k in ksm if k // 1000 == g])
            cmi = np.searchsorted(ksm, cm)
            nu_c, _, idc, wc = nu_of(PS, cm, wm, N)
            Qc, _ = C.Q_of(models["binned"], PS, sx, wc, idc, len(cm), G)
            pred_c = ysm[cmi, 0] * nu_c * Qc            # per (seta, sphi)
            cell_pred = np.zeros(C.NSC)
            cell_prel = np.full(C.NSC, np.nan)
            cell_ymc = np.zeros(C.NSC)
            for j, k in enumerate(cm):
                base = (k % 1000) * 4
                cell_pred[base:base + 4] = pred_c[j] * share_run
                cell_prel[base:base + 4] = ysm[cmi[j], 1] / ysm[cmi[j], 0]
                cell_ymc[base:base + 4] = ysm[cmi[j], 0]
            yDc, yDrel = np.full(C.NSC, np.nan), np.full(C.NSC, np.nan)
            for k, y, ye in zip(ksd, ysd[:, 0], ysd[:, 1]):
                if k // 1000 == g:
                    yDc[k % 1000], yDrel[k % 1000] = y, ye / y
            seta = (np.arange(C.NSC) // 4) // C.NPHI
            band = band_of_seta(seta)
            m = np.full(C.NSC, np.nan)
            for bnd in range(C.NE):
                # frozen cell-use rule (Y_data >= 30, Y_MC >= 30, relative error < 0.5) applies to the map as to every fit;
                # a cell that fails gets no m (M2 = 1 for its pairs)
                with np.errstate(invalid="ignore"):
                    s = ((band == bnd) & np.isfinite(yDc) & (cell_pred > 0) & (yDc >= 30) & (cell_ymc >= 30)
                         & (np.hypot(yDrel, cell_prel) < 0.5))
                shD, shP = yDc[s] / yDc[s].sum(), cell_pred[s] / cell_pred[s].sum()
                mm = np.sqrt(shD / shP)
                mm = mm / np.sum(shP * mm)                       # sum_c w_c m_c = 1 in the band
                m[np.flatnonzero(s)] = mm
            mmap[g] = m
            # statistical variance of each m (from the yield errors): m^2 - var is the unbiased estimate of m^2
            mvar[g] = (m * 0.5 * np.hypot(yDrel, cell_prel)) ** 2
        # M2 per MC pair of the main pair set: run-averaged m^2 of its (seta, sphi) cell
        P.M2 = np.ones(len(P.gap))
        seta_i, sphi_i = M.seta.to_numpy()[P.idx], M.sphi.to_numpy()[P.idx]
        for g in (1, 2, 3):
            sel = P.gap == g
            base = (seta_i[sel] * C.NPHI + sphi_i[sel]) * 4
            cells = base[:, None] + np.arange(4)[None, :]
            m2 = np.nan_to_num(np.maximum(mmap[g][cells] ** 2 - mvar[g][cells], 0.0), nan=1.0)
            P.M2[sel] = m2 @ share_run
        for name, mdl in models.items():
            fits[name] = C.fit_cells(mdl, P, w, idx, r, e, use, G=G, x0=fits[name]["x"])
        Rsp[f"iter{it}"] = dict(M2_mean=float(np.mean(P.M2)), M2_sd=float(np.std(P.M2)))
    Rsp["m"] = mmap
    Rsp["m_statvar"] = mvar
    R["spatial"] = Rsp
    # ---------------------------------------------------------------- close-pair dR and local density
    xb = fits["binned"]["x"]
    out = {}
    for setname, gs, ps in (("dr", "GR", "PR"), ("nd", "GN", "PN")):
        kd2, yd2 = yd(X, gs, "data", wd, tails, kpd, weighted, by_pt=False)
        km2, ym2 = yd(X, gs, "mc", wm, tails, kpm, True, sample="M", by_pt=False)
        k2, a2, b2 = align(kd2, yd2, km2, ym2)
        Pp = X[ps]
        Pp.M2 = np.ones(len(Pp.gap))
        nu2, snu2, idx2, w2 = nu_of(Pp, k2, wm, N)
        Q2, _ = C.Q_of(models["binned"], Pp, xb, w2, idx2, len(k2), G)
        r2, e2, _ = ratio_obs(a2, b2, nu2 * Q2)
        nmean = np.bincount(idx2[idx2 >= 0], weights=(w2 * M.ndens.to_numpy()[Pp.idx])[idx2 >= 0],
                            minlength=len(k2)) / np.bincount(idx2[idx2 >= 0], weights=w2[idx2 >= 0], minlength=len(k2))
        out[setname] = dict(keys=k2, r=r2, e=e2, yD=a2[:, 0], yM=b2[:, 0], nmean=nmean)
    kd3, yd3 = yd(X, "GN", "dref", wd, tails, kpd, weighted, by_pt=False)
    km3, ym3 = yd(X, "GN", "mref", wm, tails, kpm, True, sample="M", by_pt=False)
    k3, a3, b3 = align(kd3, yd3, km3, ym3)
    Pr = X["PNref"]
    Pr.M2 = np.ones(len(Pr.gap))
    nu3, _, idx3, w3 = nu_of(Pr, k3, wm, N)
    r3, e3, _ = ratio_obs(a3, b3, nu3)
    out["nd_ref"] = dict(keys=k3, r=r3, e=e3, yD=a3[:, 0], yM=b3[:, 0])
    R["drnd"] = out
    # ---------------------------------------------------------------- holdout tasks
    R["tasks"] = tasks(X, b, wd, wm, tails, G)
    R["seconds"] = time.time() - t0
    return R


def tasks(X, b, wd, wm, tails, G):
    D, M = X["D"], X["M"]
    weighted = b > 0
    odd, even = D.parity.to_numpy() == 1, D.parity.to_numpy() == 0
    EV = X["EV"]
    we = C.poisson_w(EV["fcode"], EV["ev"], b, 1)
    c_eo = we[EV["parity"] == 0].sum() / we[EV["parity"] == 1].sum()
    wde = np.where(even, wd, 0.0)
    # odd-only parent k and normalisation (even-only parent k for the test yields)
    kpo = C.parent_k(D[odd], wd[odd], tails, weighted)
    kpe = C.parent_k(D[even], wd[even], tails, weighted)
    kpm = C.parent_k(M, wm, tails, True)
    No = C.normalisation(D, M, wd, wm, tails, kpo, kpm, weighted, sel_d=odd)
    T = dict(c_eo=c_eo, N_odd=No)
    # calibration cells (odd, pT split)
    kd_, yo = yd(X, "G4", "odd", wd, tails, kpo, weighted)
    km_, ym = yd(X, "G4", "mc", wm, tails, kpm, True, sample="M")
    keys, yDa, yMa = align(kd_, yo, km_, ym)
    P = X["P4"]
    P.M2 = np.ones(len(P.gap))
    nu, snu, idx, w = nu_of(P, keys, wm, No)
    r, e, use = ratio_obs(yDa, yMa, nu)
    gk, dbk, ebk, _ = C.unkey(keys)
    d0hi = np.array([C.D0E[int(g)][int(db) + 1] for g, db in zip(gk, dbk)])
    # leave-one-gap-out: weak-prior all-|d0| ramp fit per gap
    logo = {}
    for g in (1, 2, 3):
        mdl = C.RampModel(gaps=(g,))
        f = C.fit_cells(mdl, P, w, idx, r, e, use & (gk == g), G=G)
        _, dl, ls, _ = mdl.unpack(f["x"])
        nm = mdl.names()
        sd = np.sqrt(np.diag(f["cov"]))
        logo[g] = dict(delta=float(dl[g]), lns=float(ls[g]), sdelta=float(sd[nm.index(f"delta[{g}]")]), slns=float(sd[nm.index(f"lns[{g}]")]),
                       chi2=f["chi2"], ndf=f["ndf"])
    pri = {}
    for g in (1, 2, 3):
        o = [j for j in (1, 2, 3) if j != g]
        pri[g] = (float(np.sqrt(np.mean([logo[j]["delta"] ** 2 + logo[j]["sdelta"] ** 2 for j in o]))),
                  float(np.sqrt(np.mean([logo[j]["lns"] ** 2 + logo[j]["slns"] ** 2 for j in o]))))
    T["logo"], T["priors"] = logo, pri
    # test regions (even) and MC
    kte, yte = X["GT"]["even"].keys, C.yields(D, X["GT"]["even"], wde, tails, kpe, weighted, lambda t: TASKS[int(t)][0], None)
    ktm, ytm = X["GT"]["mc"].keys, C.yields(M, X["GT"]["mc"], wm, tails, kpm, True, lambda t: TASKS[int(t)][0], None)
    PT = X["PT"]
    PT.M2 = np.ones(len(PT.gap))
    tk = np.arange(len(TASKS))
    nuT, snuT, idxT, wT = nu_of(PT, tk, wm, No)
    yE = np.full((len(TASKS), 5), np.nan); yE[kte.astype(int)] = yte
    yMt = np.full((len(TASKS), 5), np.nan); yMt[ktm.astype(int)] = ytm
    res = []
    fitsB = {}
    for (g, (lo, hi)) in sorted({(t[0], tuple(t[1])) for t in TASKS}):
        mdl = C.RampModel(gaps=(g,), priors={g: pri[g]})
        cal = use & (gk == g) & (d0hi <= lo + 1e-9)
        f = C.fit_cells(mdl, P, w, idx, r, e, cal, G=G)
        fitsB[(g, lo)] = dict(x=f["x"], cov=f["cov"], chi2=f["chi2"], ndf=f["ndf"], names=mdl.names(), ncal=int(cal.sum()))
        for t, (tg, tb, te) in enumerate(TASKS):
            if tg != g or tb[0] != lo:
                continue

            def QT(x, t=t):
                Q, _ = C.Q_of(mdl, PT, x, wT, idxT, len(TASKS), G)
                return Q[t:t + 1]
            q, J = C.grad(QT, f["x"])
            q = float(q[0])
            scale = yMt[t, 0] * nuT[t] * c_eo
            Pv = scale * q
            rel_mc = float(np.hypot(yMt[t, 1] / yMt[t, 0], snuT[t] / nuT[t]))
            rel_model = float(np.sqrt(max(float(J @ f["cov"] @ J.T), 0.0))) / q if q else np.nan
            sP2 = Pv ** 2 * (rel_mc ** 2 + rel_model ** 2)
            num = yE[t, 0] - Pv
            pull = num / np.sqrt(yE[t, 1] ** 2 + sP2)
            # sideband version (same prediction model, sideband yields)
            Psb = yMt[t, 2] * nuT[t] * c_eo * q
            res.append(dict(task=t, gap=g, B=lo, B_next=hi, eta=te, yE=yE[t, 0], yE_err=yE[t, 1], P=Pv, P_err=float(np.sqrt(sP2)), num=num,
                            rel_mc=rel_mc, rel_model=rel_model, scale=scale,
                            pull=pull, q=q, yE_sb=yE[t, 2], P_sb=Psb, num_sb=yE[t, 2] - Psb,
                            pull_sb=(yE[t, 2] - Psb) / np.sqrt(yE[t, 3] ** 2 + sP2 * (Psb / Pv) ** 2) if Pv else np.nan))
    T["results"] = res
    T["fits"] = fitsB
    if b == 0:
        T["gp"] = gp_tasks(X, wd, wm, tails, kpo, kpe, kpm, No, c_eo, res)
        T["cell_pulls"] = cell_pulls(X, wd, wm, tails, kpe, kpm, No, c_eo, fitsB, G)
    return T


def cell_pulls(X, wd, wm, tails, kpe, kpm, No, c_eo, fitsB, G):
    """Per (gap, d0 bin, eta band) test-region cells (even, pT-integrated): pulls of the task predictions."""
    D = X["D"]
    even = D.parity.to_numpy() == 0
    kd_, ye = yd(X, "G3", "even", np.where(even, wd, 0.0), tails, kpe, False)
    km_, ym = yd(X, "G3", "mc", wm, tails, kpm, True, sample="M")
    keys, yEa, yMa = align(kd_, ye, km_, ym)
    P3 = X["P3"]
    P3.M2 = np.ones(len(P3.gap))
    nu, snu, idx, w = nu_of(P3, keys, wm, No)
    gk, dbk, ebk, _ = C.unkey(keys)
    out = []
    for (g, lo), f in fitsB.items():
        hi = [t[1][1] for t in TASKS if t[0] == g and t[1][0] == lo][0]
        mdl = C.RampModel(gaps=(g,))
        for j, k in enumerate(keys):
            dlo, dhi = C.D0E[int(gk[j])][int(dbk[j])], C.D0E[int(gk[j])][int(dbk[j]) + 1]
            if gk[j] != g or dlo < lo - 1e-9 or dhi > hi + 1e-9 or not (yEa[j, 0] > 0 and yMa[j, 0] > 0):
                continue

            def Qj(x, j=j):
                Q, _ = C.Q_of(mdl, P3, x, w, idx, len(keys), G)
                return Q[j:j + 1]
            q, J = C.grad(Qj, f["x"])
            sc = yMa[j, 0] * nu[j] * c_eo
            Pv = sc * float(q[0])
            sP2 = Pv ** 2 * ((yMa[j, 1] / yMa[j, 0]) ** 2 + (snu[j] / nu[j]) ** 2) + sc ** 2 * float(J @ f["cov"] @ J.T)
            out.append(dict(gap=int(g), B=lo, d0_lo=float(dlo), d0_hi=float(dhi), eta=int(ebk[j]), yE=float(yEa[j, 0]), P=Pv,
                            pull=float((yEa[j, 0] - Pv) / np.sqrt(yEa[j, 1] ** 2 + sP2)), r_obs=float(yEa[j, 0] / sc), r_pred=float(q[0]),
                            r_obs_err=float(yEa[j, 1] / sc), r_pred_err=float(np.sqrt(sP2) / sc)))
    return out


def gp_tasks(X, wd, wm, tails, kpo, kpe, kpm, No, c_eo, res):
    """GP comparison on the same tasks: ln R2 of the calibration d0 bins (odd, pT-integrated) vs bin centre."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF
    D = X["D"]
    odd = D.parity.to_numpy() == 1
    kd_, yo = yd(X, "G3", "odd", np.where(odd, wd, 0.0), tails, kpo, False)
    km_, ym = yd(X, "G3", "mc", wm, tails, kpm, True, sample="M")
    keys, yOa, yMa = align(kd_, yo, km_, ym)
    P3 = X["P3"]
    P3.M2 = np.ones(len(P3.gap))
    nu, snu, idx, w = nu_of(P3, keys, wm, No)
    gk, dbk, ebk, _ = C.unkey(keys)
    # probe-d0 mean of each calibration cell and of each test region (MC signal-weighted)
    d0m = np.bincount(idx[idx >= 0], weights=(w * P3.leg["a"]["d0"])[idx >= 0], minlength=len(keys)) / np.bincount(idx[idx >= 0], weights=w[idx >= 0], minlength=len(keys))
    PT = X["PT"]
    nuT, snuT, idxT, wT = nu_of(PT, np.arange(len(TASKS)), wm, No)
    d0T = np.bincount(idxT[idxT >= 0], weights=(wT * PT.leg["a"]["d0"])[idxT >= 0], minlength=len(TASKS)) / np.bincount(idxT[idxT >= 0], weights=wT[idxT >= 0], minlength=len(TASKS))
    out = []
    for rr in res:
        t, g, lo, e = rr["task"], rr["gap"], rr["B"], rr["eta"]
        sel = (gk == g) & (ebk == e) & np.array([C.D0E[int(gg)][int(bb) + 1] <= lo + 1e-9 for gg, bb in zip(gk, dbk)]) & (yOa[:, 0] > 30) & (yMa[:, 0] > 30)
        x = d0m[sel][:, None]
        y = np.log(yOa[sel, 0] / (yMa[sel, 0] * nu[sel]))
        sy = np.hypot(yOa[sel, 1] / yOa[sel, 0], yMa[sel, 1] / yMa[sel, 0])
        kern = ConstantKernel(0.01, (1e-5, 1.0)) * RBF(1.0, (0.1, 20.0))
        mu0 = np.average(y, weights=1 / sy ** 2)
        gp = GaussianProcessRegressor(kern, alpha=sy ** 2, normalize_y=False, n_restarts_optimizer=3, random_state=0)
        gp.fit(x, y - mu0)
        m, s = gp.predict(np.array([[d0T[t]]]), return_std=True)
        lnP = mu0 + float(m[0])
        obs = np.log(rr["yE"] / rr["scale"])
        sobs = rr["yE_err"] / rr["yE"]
        den = np.sqrt(sobs ** 2 + s[0] ** 2 + rr["rel_mc"] ** 2)
        out.append(dict(task=t, gap=g, B=lo, eta=e, d0_test_mean=float(d0T[t]), lnR_obs=float(obs), obs_rel_err=float(sobs),
                        lnR_gp=lnP, gp_sd=float(s[0]), pull_gp=float((obs - lnP) / den),
                        lnR_ramp=float(np.log(rr["q"])), ramp_sd=float(rr["rel_model"]),
                        pull_ramp_log=float((obs - np.log(rr["q"])) / np.sqrt(sobs ** 2 + rr["rel_model"] ** 2 + rr["rel_mc"] ** 2)),
                        n_cal_points=int(sel.sum()), kernel=str(gp.kernel_)))
    return out


def run(kind, reps, procs):
    OUTD.mkdir(parents=True, exist_ok=True)
    todo = [b for b in reps if not (OUTD / f"{kind}_{b:03d}.pkl").exists()]
    print(f"{kind}: {len(todo)} replicas to run", flush=True)
    t0 = time.time()

    def save(R):
        p = OUTD / f"{kind}_{R['replica']:03d}.pkl"
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(R))
        tmp.replace(p)
    if procs <= 1:
        for b in todo:
            R = replica(b, kind)
            save(R)
            print(f"{time.time() - t0:7.0f}s {kind} {b} {R['seconds']:.0f}s", flush=True)
        return
    with ProcessPoolExecutor(procs) as ex:      # save each replica as soon as it finishes (a slow one must not hold the rest)
        futs = [ex.submit(replica, b, kind) for b in todo]
        for fu in as_completed(futs):
            R = fu.result()
            save(R)
            print(f"{time.time() - t0:7.0f}s {kind} {R['replica']} {R['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv
    kind = a[a.index("--kind") + 1]
    lo, hi = (int(x) for x in a[a.index("--replicas") + 1].split("-"))
    procs = int(a[a.index("--procs") + 1]) if "--procs" in a else 1
    run(kind, range(lo, hi), procs)
