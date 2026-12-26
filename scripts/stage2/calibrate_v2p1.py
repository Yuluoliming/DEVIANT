"""Stage 2A v2.1 K_S0 calibration (rules: configs/stage2a_rules.json amended by configs/stage2a_v2p1_rules.json, frozen
2026-12-17 07:12:59 before any v2.1 fit). Same code path as scripts/stage2/calibrate_v2.py (v2, unchanged) with:
  parent k     per (gap, probe |eta| band, probe-pT bin) and the K / R tables of deviant.kpar21 (D1)
  saturated    complete parallel variant: own sideband refit, own joint spatial map, own close-pair / density Q,
               'model_sat' predictions in all three holdout task classes (D2)
  replicas     main 200, null 80, swap 80 (pre-registered), inj 20 (D3, D4)

kinds:  main  golden DoubleMuon data vs LO DY thirds 0 + 1
        null  pseudo-data = LO third 1 (weighted, truth S = 1) vs templates = LO third 0
        swap  pseudo-data = LO third 0 vs templates = LO third 1
        inj   as null, pseudo-data weights x S_inj(a) S_inj(b) (beta = 0.05 in every gap, 0.95 at gap 3 |d0| >= 2 cm)
python scripts/stage2/calibrate_v2p1.py --kind main --replicas 0-201 --procs 24  ->  outputs/stage2/replicas_v2p1/<kind>_<b>.pkl"""
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import block_diag

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402
from deviant import copula as CO   # noqa: E402
from deviant import kpar21 as K21   # noqa: E402
from deviant import pu as PU   # noqa: E402
from deviant.frozen import load_frozen   # noqa: E402

RULES21 = load_frozen(ROOT / "configs" / "stage2a_v2p1_rules.json")
OUTD = ROOT / "outputs" / "stage2" / "replicas_v2p1"
TASKS_IN = [(g, b, e) for g in (1, 2, 3) for b in C1.RULES["holdout_tasks"]["boundaries"][str(g)] for e in range(C1.NE)]
PT_TASKS = [(2, e, -1) for e in range(C1.NE)] + [(3, e, s) for e in range(C1.NE) for s in (0, 1)]
LOGO_TASKS = [(k, e) for k in (1, 2, 3) for e in range(C1.NE)]
LOGO_SRC = {1: (2,), 3: (2,), 2: (1, 3)}
SMALL = {1: 0.5, 2: 0.5, 3: 1.0}
RUN_SHARES = np.array([0.236793395177881, 0.266738055448271, 0.29663768034828775, 0.19983086902556035])   # Stage 1A data ref
RHO_GRID = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]
KK_IN = K21.kk_task([(g, e) for g, _, e in TASKS_IN])
KK_PT = K21.kk_task([(g, e) for g, e, _ in PT_TASKS])
KK_LOGO = K21.kk_task(LOGO_TASKS)
CTX = {}


def s_inj(pt, dxy, gap):
    return (1 + 0.05 * np.log(pt / 2.0)) * np.where((gap == 3) & (np.abs(dxy) >= 2.0), 0.95, 1.0)


# ------------------------------------------------------------------------------------------------ setup (once per process)
def pu_weights(T):
    rule = load_frozen(ROOT / "configs" / "pu_reweight_rule_stage1.json")
    tab = load_frozen(ROOT / "configs" / "pu_table_stage1_lo.json")
    return T.weight.to_numpy() * PU.apply(T.ngoodpv.to_numpy(), tab, rule)


def setup(kind):
    if CTX.get("kind") == kind:
        return CTX
    CTX.clear()
    closure = kind in ("null", "inj", "swap")
    tpd = 0 if kind == "swap" else 1     # pseudo-data third (templates: the other one)
    T = pd.read_parquet(ROOT / "data" / "stage2" / "ks_mc01.parquet")
    assert T.third.isin([0, 1]).all(), "eval third present"
    T = C.prep2(T)
    T["wpu"] = pu_weights(T)
    if closure:
        D, M = T[T.third == tpd].copy(), T[T.third == 1 - tpd].copy()
        u = CO.uniform("run", D.fcode.to_numpy().astype(np.int64), D.ev.to_numpy().astype(np.int64))
        D["srun"] = np.searchsorted(np.cumsum(RUN_SHARES)[:-1], u, side="right").astype(np.int64)
        D["wdat"] = D.wpu.to_numpy()
        if kind == "inj":
            g = D.gap.to_numpy()
            D["wdat"] *= s_inj(D.pt1.to_numpy(), D.dxy1.to_numpy(), g) * s_inj(D.pt2.to_numpy(), D.dxy2.to_numpy(), g)
    else:
        D = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
        D = C.prep2(D[D.golden & (D.tag == "sel10")])
        D["wdat"] = 1.0
        M = T
    D, M = D.reset_index(drop=True), M.reset_index(drop=True)
    X = dict(kind=kind, closure=closure, D=D, M=M)
    kD, kM = C1.main_cell(D), C1.main_cell(M)
    par = D.parity.to_numpy()
    odd, even = par == 1, par == 0
    refD, refM = D.ref.to_numpy(), M.ref.to_numpy()
    X["G4"] = dict(all=C1.Groups(kD), mc=C1.Groups(kM), odd=C1.Groups(np.where(odd, kD, -1)))
    X["P4"], X["P4s"] = C.PairSet2(M, kM), C.PairSet2(M, kM, sat=True)
    iD = D.kb.to_numpy() * 10 + D.zb.to_numpy()
    iM = M.kb.to_numpy() * 10 + M.zb.to_numpy()
    loD, loM = D.ptmax.to_numpy() < 4.0, M.ptmax.to_numpy() < 4.0
    X["GI"] = dict(all=C1.Groups(np.where(refD, iD, -1)), odd=C1.Groups(np.where(refD & odd, iD, -1)),
                   odd_lo=C1.Groups(np.where(refD & odd & loD, iD, -1)), mc=C1.Groups(np.where(refM, iM, -1)),
                   mc_lo=C1.Groups(np.where(refM & loM, iM, -1)))
    X["PI"], X["PIs"] = C.PairSet2(M, np.where(refM, iM, -1)), C.PairSet2(M, np.where(refM, iM, -1), sat=True)
    X["PIlo"] = C.PairSet2(M, np.where(refM & loM, iM, -1))
    tD, tM = np.full(len(D), -1), np.full(len(M), -1)
    for t, (g, (lo, hi), e) in enumerate(TASKS_IN):
        tD[(D.gap == g) & (D.eba == e) & (D.d0a >= lo) & (D.d0a < hi) & even] = t
        tM[(M.gap == g) & (M.eba == e) & (M.d0a >= lo) & (M.d0a < hi)] = t
    X["GT"] = dict(even=C1.Groups(tD), mc=C1.Groups(tM))
    X["PT"] = C.PairSet2(M, tM)
    X["GPc"] = dict(odd=C1.Groups(np.where(odd & ~refD & loD, kD, -1)), mc=C1.Groups(np.where(~refM & loM, kM, -1)))
    X["PPc"] = C.PairSet2(M, np.where(~refM & loM, kM, -1))

    def pt_tid(S, sel):
        t = np.full(len(S), -1)
        g, e, d0, pa = S.gap.to_numpy(), S.eba.to_numpy(), S.d0a.to_numpy(), S.pta.to_numpy()
        for i, (tg, te, ts) in enumerate(PT_TASKS):
            m = sel & (g == tg) & (e == te) & (pa >= 4.0) & ~S.ref.to_numpy()
            if ts >= 0:
                m &= (d0 < 1.0) if ts == 0 else (d0 >= 1.0)
            t[m] = i
        return t
    X["GPT"] = dict(even=C1.Groups(pt_tid(D, even)), mc=C1.Groups(pt_tid(M, np.ones(len(M), bool))))
    X["PPT"] = C.PairSet2(M, pt_tid(M, np.ones(len(M), bool)))

    def logo_tid(S, sel):
        t = np.full(len(S), -1)
        for i, (k, e) in enumerate(LOGO_TASKS):
            t[sel & (S.gap.to_numpy() == k) & (S.eba.to_numpy() == e) & ~S.ref.to_numpy()] = i
        return t
    X["GLT"] = dict(even=C1.Groups(logo_tid(D, even)), mc=C1.Groups(logo_tid(M, np.ones(len(M), bool))))
    X["PLT"] = C.PairSet2(M, logo_tid(M, np.ones(len(M), bool)))
    sD = D.gap.to_numpy() * 1000 + (D.seta.to_numpy() * C1.NPHI + D.sphi.to_numpy()) * 4 + D.srun.to_numpy()
    sM = M.gap.to_numpy() * 1000 + (M.seta.to_numpy() * C1.NPHI + M.sphi.to_numpy())
    X["GS"] = dict(data=C1.Groups(sD), mc=C1.Groups(sM), refrun=C1.Groups(np.where(refD, D.srun.to_numpy(), -1)))
    X["PS"] = C.PairSet2(M, sM)
    X["GR"] = dict(data=C1.Groups(D.gap.to_numpy() * 1000 + D.drb.to_numpy()), mc=C1.Groups(M.gap.to_numpy() * 1000 + M.drb.to_numpy()))
    X["PR"] = C.PairSet2(M, M.gap.to_numpy() * 1000 + M.drb.to_numpy())
    X["GN"] = dict(data=C1.Groups(D.gap.to_numpy() * 1000 + D.ndb.to_numpy()), mc=C1.Groups(M.gap.to_numpy() * 1000 + M.ndb.to_numpy()),
                   dref=C1.Groups(np.where(refD, 9000 + D.ndb.to_numpy(), -1)), mref=C1.Groups(np.where(refM, 9000 + M.ndb.to_numpy(), -1)))
    X["PN"] = C.PairSet2(M, M.gap.to_numpy() * 1000 + M.ndb.to_numpy())
    X["PNref"] = C.PairSet2(M, np.where(refM, 9000 + M.ndb.to_numpy(), -1))
    # saturated views (own M2; l = min(l, ln 2))
    for n in ("PT", "PPc", "PPT", "PLT", "PS", "PR", "PN", "PNref"):
        X[n + "s"] = K21.sat_view(X[n])
    if closure:
        man = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
        ev = []
        for f in man["files"]:
            if f["dataset"] == "dy_lo_mlm" and f["job"] == "skim_v2":
                e = pd.read_parquet(ROOT / f["out"] / "events.parquet", columns=["ev", "event", "third", "weight", "ngoodpv"],
                                    filters=[("third", "==", tpd)])
                e["fcode"] = np.uint64(zlib.crc32(f"{f['dataset']}__{Path(f['out']).name}".encode()))
                ev.append(e)
        E = pd.concat(ev, ignore_index=True)
        assert (E.third == tpd).all()
        X["EV"] = dict(fcode=E.fcode.to_numpy().astype(np.uint64), ev=E.ev.to_numpy(), parity=(E.event.to_numpy() % 2).astype(np.int8),
                       w=pu_weights(E))
    else:
        from deviant.lumimask import LumiMask
        LM = LumiMask()
        man = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
        ev = []
        for f in man["files"]:
            if f["dataset"] in ("data_G", "data_H"):
                e = pd.read_parquet(ROOT / f["out"] / "events.parquet", columns=["ev", "run", "lumi", "event"])
                e = e[LM.mask(e.run.to_numpy(), e.lumi.to_numpy())]
                e["fcode"] = np.uint64(zlib.crc32(f"{f['dataset']}__{Path(f['out']).name}".encode()))
                ev.append(e)
        E = pd.concat(ev, ignore_index=True)
        X["EV"] = dict(fcode=E.fcode.to_numpy().astype(np.uint64), ev=E.ev.to_numpy(), parity=(E.event.to_numpy() % 2).astype(np.int8),
                       w=np.ones(len(E)))
    CTX.update(X)
    return CTX


# ------------------------------------------------------------------------------------------------ helpers
def yd(X, gset, name, w, tails, kp, weighted, kkey, sample="D"):
    G = X[gset][name]
    return G.keys, K21.yields21(X[sample], G, w, tails, kp, weighted, kkey)


def align(kd, yd_, km, ym):
    pos = {int(k): i for i, k in enumerate(km)}
    keys = [int(k) for k in kd if int(k) in pos]
    a = np.array([yd_[np.searchsorted(kd, k)] for k in keys])
    b = np.array([ym[pos[k]] for k in keys])
    return np.array(keys, np.int64), a.reshape(-1, 5), b.reshape(-1, 5)


def ratio_obs(yDa, yMa, nu, col_y=0):
    """Data / (MC nu) per cell with the Stage 1A cell-use rule; col_y 0 fit yields, 2 sideband yields."""
    ce = col_y + 1
    with np.errstate(invalid="ignore", divide="ignore"):
        r = yDa[:, col_y] / (yMa[:, col_y] * nu)
        e = np.abs(r) * np.hypot(yDa[:, ce] / yDa[:, col_y], yMa[:, ce] / yMa[:, col_y])
        use = (yDa[:, col_y] >= 30) & (yMa[:, col_y] >= 30) & np.isfinite(e) & (e > 0) & (e / np.abs(r) < 0.5)
    return r, e, use


def lite(f, names):
    return dict(x=np.asarray(f["x"]), cov=np.asarray(f["cov"]), chi2=float(f["chi2"]), ndf=int(f["ndf"]), ok=bool(f["ok"]),
                pinned=f.get("pinned", []), names=names)


def iso_yields(X, gname, mname, wd, wm, tails, kp_d, kp_m, weighted):
    kd_, yD_ = yd(X, "GI", gname, wd, tails, kp_d, weighted, K21.kk_iso)
    km_, yM_ = yd(X, "GI", mname, wm, tails, kp_m, True, K21.kk_iso, sample="M")
    return align(kd_, yD_, km_, yM_)


def iso_fit(Y, P, wm, col=0):
    keys, a, c = Y
    r, e, use = ratio_obs(a, c, np.ones(len(keys)), col_y=col)
    f = C.isotropy_fit(r, e, use, keys, P, wm[P.idx] * P.sbw)
    f.update(keys=keys, r=r, e=e, use=use, yD=a[:, col], yM=c[:, col])
    f.pop("pulls", None)
    return f


def kp_lite(kp):
    return {"|".join(str(v) for v in k): float(x) for k, x in kp.items()}


# ------------------------------------------------------------------------------------------------ spatial map (one variant)
def spatial_map(X, PS, P_fit, mdl, x, F, wm, N, G, ksd, ysd, ksm, ysm, share_run):
    band = C.band_of_cell()
    mraw = np.full((4, C1.NSC), np.nan)
    mvar = np.zeros((4, C1.NSC))
    wsh = np.zeros((4, C1.NSC))
    mstar, pvar, tau2 = np.ones((4, C1.NSC)), np.zeros((4, C1.NSC)), np.zeros(4)
    for g in (1, 2, 3):
        cm = np.array([k for k in ksm if k // 1000 == g])
        cmi = np.searchsorted(ksm, cm)
        nu_c, _, idc, wc = C.nu_of2(PS, cm, wm, N, 0, F)
        PS.M2 = np.ones(len(PS.gap))
        Qc, _ = C.Q_of2(mdl, PS, x, wc, idc, len(cm), G)
        pred_c = ysm[cmi, 0] * nu_c * Qc
        cell_pred, cell_prel, cell_ymc = np.zeros(C1.NSC), np.full(C1.NSC, np.nan), np.zeros(C1.NSC)
        for j, k in enumerate(cm):
            base = (k % 1000) * 4
            cell_pred[base:base + 4] = pred_c[j] * share_run
            cell_prel[base:base + 4] = ysm[cmi[j], 1] / ysm[cmi[j], 0]
            cell_ymc[base:base + 4] = ysm[cmi[j], 0]
        yDc, yDrel = np.full(C1.NSC, np.nan), np.full(C1.NSC, np.nan)
        for k, y, ye in zip(ksd, ysd[:, 0], ysd[:, 1]):
            if k // 1000 == g:
                yDc[k % 1000], yDrel[k % 1000] = y, ye / y
        m = np.full(C1.NSC, np.nan)
        for bnd in range(C1.NE):
            with np.errstate(invalid="ignore"):
                s = ((band == bnd) & np.isfinite(yDc) & (cell_pred > 0) & (yDc >= 30) & (cell_ymc >= 30)
                     & (np.hypot(yDrel, cell_prel) < 0.5))
            shD, shP = yDc[s] / yDc[s].sum(), cell_pred[s] / cell_pred[s].sum()
            mm = np.sqrt(shD / shP)
            mm = mm / np.sum(shP * mm)
            m[np.flatnonzero(s)] = mm
            wsh[g, np.flatnonzero(s)] = shP
        mraw[g] = m
        mvar[g] = (m * 0.5 * np.hypot(yDrel, cell_prel)) ** 2
        ms, pv, t2, _ = C.eb_shrink(m, mvar[g], band, wsh[g])
        mstar[g], pvar[g], tau2[g] = ms, pv, t2
    # pair factor E[m^2] = m*^2 + p, run-averaged, on the fit pair set
    M = X["M"]
    P_fit.M2 = np.ones(len(P_fit.gap))
    seta_i, sphi_i = M.seta.to_numpy()[P_fit.idx], M.sphi.to_numpy()[P_fit.idx]
    for g in (1, 2, 3):
        sel = P_fit.gap == g
        cl = ((seta_i[sel] * C1.NPHI + sphi_i[sel]) * 4)[:, None] + np.arange(4)[None, :]
        P_fit.M2[sel] = (mstar[g][cl] ** 2 + pvar[g][cl]) @ share_run
    return dict(m_raw=mraw, m_statvar=mvar, m_shrunk=mstar, p_shrunk=pvar, tau2=tau2, wshare=wsh)


def drnd(X, Y, bmdl, xb, F, wm, N, G, sat):
    """close-pair dR and local-density ratios with Q of one variant (yields Y shared)."""
    M = X["M"]
    out = {}
    sfx = "s" if sat else ""
    for setname, ps in (("dr", "PR"), ("nd", "PN")):
        k2, a2, b2 = Y[setname]
        Pp = X[ps + sfx]
        Pp.M2 = np.ones(len(Pp.gap))
        nu2, _, idx2, w2 = C.nu_of2(Pp, k2, wm, N, 0, F)
        Q2, _ = C.Q_of2(bmdl, Pp, xb, w2, idx2, len(k2), G)
        r2, e2, _ = ratio_obs(a2, b2, nu2 * Q2)
        nmean = np.bincount(idx2[idx2 >= 0], weights=(w2 * M.ndens.to_numpy()[Pp.idx])[idx2 >= 0], minlength=len(k2)) / \
            np.bincount(idx2[idx2 >= 0], weights=w2[idx2 >= 0], minlength=len(k2))
        out[setname] = dict(keys=k2, r=r2, e=e2, yD=a2[:, 0], yM=b2[:, 0], nmean=nmean)
    k3, a3, b3 = Y["nd_ref"]
    Pr = X["PNref" + sfx]
    Pr.M2 = np.ones(len(Pr.gap))
    nu3, _, idx3, w3 = C.nu_of2(Pr, k3, wm, N, 0, F)
    Q3, _ = C.Q_of2(bmdl, Pr, xb, w3, idx3, len(k3), G)
    r3, e3, _ = ratio_obs(a3, b3, nu3 * Q3)
    nm3 = np.bincount(idx3[idx3 >= 0], weights=(w3 * M.ndens.to_numpy()[Pr.idx])[idx3 >= 0], minlength=len(k3)) / \
        np.bincount(idx3[idx3 >= 0], weights=w3[idx3 >= 0], minlength=len(k3))
    out["nd_ref"] = dict(keys=k3, r=r3, e=e3, yD=a3[:, 0], yM=b3[:, 0], nmean=nm3)
    return out


# ------------------------------------------------------------------------------------------------ one replica
def replica(b, kind):
    X = setup(kind)
    t0 = time.time()
    D, M = X["D"], X["M"]
    wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), b, 1) * D.wdat.to_numpy()
    wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), b, 2)
    weighted = b > 0 or X["closure"]
    rng = np.random.default_rng(10_000 + b)
    G = np.ones(4)
    if b > 0:
        G[2], G[3] = 1 + rng.normal() * C1.SIG_GREL[2], 1 + rng.normal() * C1.SIG_GREL[3]
    R = dict(replica=b, kind=kind, G=G.copy(), version="v2.1")
    tails = C1.tails_from(M, wm)
    kpd, kpm = K21.parent_k21(D, wd, tails, weighted), K21.parent_k21(M, wm, tails, True)
    R["kpar"] = dict(data=kp_lite(kpd), mc=kp_lite(kpm))
    N = K21.normalisation21(D, M, wd, wm, tails, kpd, kpm, weighted, C.NKB)
    R.update(N=N)
    # ---------------------------------------------------------------- beta_1 from isotropy (nominal and saturated)
    YI = iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, weighted)
    iso = dict(fit=iso_fit(YI, X["PI"], wm), sat=iso_fit(YI, X["PIs"], wm))
    if b == 0:
        iso["sb"], iso["sat_sb"] = iso_fit(YI, X["PI"], wm, col=2), iso_fit(YI, X["PIs"], wm, col=2)
    R["iso"] = iso
    b1, b1s = iso["fit"]["beta1"], iso["sat"]["beta1"]
    # ---------------------------------------------------------------- main cells
    P, Ps = X["P4"], X["P4s"]
    P.M2, Ps.M2 = np.ones(len(P.gap)), np.ones(len(Ps.gap))
    kd_, yDall = yd(X, "G4", "all", wd, tails, kpd, weighted, K21.kk_main)
    km_, yM = yd(X, "G4", "mc", wm, tails, kpm, True, K21.kk_main, sample="M")
    keys, yDa, yMa = align(kd_, yDall, km_, yM)
    F, Fs = C.fref(P, wm, b1), C.fref(Ps, wm, b1s)
    nu, snu, idx, w = C.nu_of2(P, keys, wm, N, 0, F)
    nus, _, idxs, ws = C.nu_of2(Ps, keys, wm, N, 0, Fs)
    r, e, use = ratio_obs(yDa, yMa, nu)
    rS, eS, useS = ratio_obs(yDa, yMa, nus)
    cells = dict(keys=keys, yD=yDa, yM=yMa, nu=nu, snu=snu, r=r, e=e, use=use, F=F, Fs=Fs, r_sat=rS, e_sat=eS, use_sat=useS)
    sb = None
    if b == 0:
        b1sb, b1sb_s = iso["sb"]["beta1"], iso["sat_sb"]["beta1"]
        Fsb, Fsb_s = C.fref(P, wm, b1sb), C.fref(Ps, wm, b1sb_s)
        nusb, _, idxsb, wsb = C.nu_of2(P, keys, wm, N, 2, Fsb)
        nusb_s, _, idxsb_s, wsb_s = C.nu_of2(Ps, keys, wm, N, 2, Fsb_s)
        rsb, esb, usesb = ratio_obs(yDa, yMa, nusb, col_y=2)
        rsb_s, esb_s, usesb_s = ratio_obs(yDa, yMa, nusb_s, col_y=2)
        cells.update(nu_sb=nusb, r_sb=rsb, e_sb=esb, use_sb=usesb, r_sb_sat=rsb_s, e_sb_sat=esb_s, use_sb_sat=usesb_s)
        sb = dict(nom=(b1sb, wsb, idxsb, rsb, esb, usesb), sat=(b1sb_s, wsb_s, idxsb_s, rsb_s, esb_s, usesb_s))
    R["cells"] = cells

    def models():
        return dict(binned=(C.BinnedModel2(beta1=b1), P, w, idx, r, e, use),
                    binned_sat=(C.BinnedModel2(beta1=b1s), Ps, ws, idxs, rS, eS, useS),
                    ramp=(C.RampModel2(beta1=b1), P, w, idx, r, e, use))
    fits = {}
    for name, (mdl, PP, ww, ii, rr, ee, uu) in models().items():
        fits[name] = C.fit_cells2(mdl, PP, ww, ii, rr, ee, uu, G=G)
    # ---------------------------------------------------------------- spatial maps (nominal and saturated), joint with S
    kr, yrr = yd(X, "GS", "refrun", wd, tails, kpd, weighted, K21.kk_mixed)
    share_run = np.zeros(4)
    share_run[kr.astype(int)] = yrr[:, 0] / np.nansum(yrr[:, 0])
    ksd, ysd = yd(X, "GS", "data", wd, tails, kpd, weighted, K21.kk_spatial_data)
    ksm, ysm = yd(X, "GS", "mc", wm, tails, kpm, True, K21.kk_spatial_mc, sample="M")
    sp = {}
    for it in range(2):
        sp["nom"] = spatial_map(X, X["PS"], P, C.BinnedModel2(beta1=b1), fits["binned"]["x"], F, wm, N, G, ksd, ysd, ksm, ysm, share_run)
        sp["sat"] = spatial_map(X, X["PSs"], Ps, C.BinnedModel2(beta1=b1s), fits["binned_sat"]["x"], Fs, wm, N, G, ksd, ysd, ksm, ysm,
                                share_run)
        for name, (mdl, PP, ww, ii, rr, ee, uu) in models().items():
            fits[name] = C.fit_cells2(mdl, PP, ww, ii, rr, ee, uu, G=G, x0=fits[name]["x"])
        sp["nom"][f"iter{it}"] = dict(M2_mean=float(np.mean(P.M2)), M2_sd=float(np.std(P.M2)))
        sp["sat"][f"iter{it}"] = dict(M2_mean=float(np.mean(Ps.M2)), M2_sd=float(np.std(Ps.M2)))
    for v in ("nom", "sat"):
        sp[v]["share_run"] = share_run
    R["spatial"], R["spatial_sat"] = sp["nom"], sp["sat"]
    R["fits"] = {n: lite(f, models()[n][0].names()) for n, f in fits.items()}
    if b == 0:
        b1sb, wsb, idxsb, rsb, esb, usesb = sb["nom"]
        for name, mdl in (("binned_sb", C.BinnedModel2(beta1=b1sb)), ("ramp_sb", C.RampModel2(beta1=b1sb))):
            R["fits"][name] = lite(C.fit_cells2(mdl, P, wsb, idxsb, rsb, esb, usesb, G=G), mdl.names())
        b1sb_s, wsb_s, idxsb_s, rsb_s, esb_s, usesb_s = sb["sat"]
        mdl = C.BinnedModel2(beta1=b1sb_s)
        R["fits"]["binned_sat_sb"] = lite(C.fit_cells2(mdl, Ps, wsb_s, idxsb_s, rsb_s, esb_s, usesb_s, G=G), mdl.names())
        for rho in RHO_GRID:
            mdl = C.BinnedModel2(beta1=b1)
            R["fits"][f"binned_rho{rho}"] = lite(C.fit_cells2(mdl, P, w, idx, r, e, use, G=G, x0=fits["binned"]["x"], rho=rho), mdl.names())
    # ---------------------------------------------------------------- red-line diagnostic (Stage 1A rule exactly; beta_1 = 0)
    gk, dbk, _, _ = C1.unkey(keys)
    small = np.array([C1.D0E[int(g)][int(d) + 1] <= SMALL[int(g)] + 1e-9 for g, d in zip(gk, dbk)])
    one = np.ones(C.NKB)
    red = {}
    for col, tag in ((0, "fit"), (2, "sb")):
        nu1, _, idx1, w1 = C.nu_of2(P, keys, wm, N, col, one)
        r1, e1, u1 = ratio_obs(yDa, yMa, nu1, col_y=col)
        rl = C1.BinnedModel(pt_binned=True, d0max=SMALL)
        f = C.fit_cells2(rl, P, w1, idx1, r1, e1, u1 & small, G=G)
        xx = dict(zip(rl.names(), f["x"]))
        red[tag] = dict(ratios=np.array([xx[f"t[{g},2]"] / xx[f"t[{g},0]"] - 1 for g in (1, 2, 3)]), ok=f["ok"], chi2=f["chi2"], ndf=f["ndf"])
    R["red"] = red
    # ---------------------------------------------------------------- close pair, local density (M2 = 1, binned S of each variant)
    Y = {}
    for setname, gs in (("dr", "GR"), ("nd", "GN")):
        kd2, yd2 = yd(X, gs, "data", wd, tails, kpd, weighted, K21.kk_mixed)
        km2, ym2 = yd(X, gs, "mc", wm, tails, kpm, True, K21.kk_mixed, sample="M")
        Y[setname] = align(kd2, yd2, km2, ym2)
    kd3, yd3 = yd(X, "GN", "dref", wd, tails, kpd, weighted, K21.kk_mixed)
    km3, ym3 = yd(X, "GN", "mref", wm, tails, kpm, True, K21.kk_mixed, sample="M")
    Y["nd_ref"] = align(kd3, yd3, km3, ym3)
    R["drnd"] = drnd(X, Y, C.BinnedModel2(beta1=b1), fits["binned"]["x"], F, wm, N, G, sat=False)
    R["drnd_sat"] = drnd(X, Y, C.BinnedModel2(beta1=b1s), fits["binned_sat"]["x"], Fs, wm, N, G, sat=True)
    # ---------------------------------------------------------------- holdout tasks
    R["tasks"] = tasks(X, b, wd, wm, tails, G, weighted)
    R["seconds"] = time.time() - t0
    return R


def pull_row(yE, yEe, yMt, yMe, nu, snu, q, J, cov, c_eo):
    scale = yMt * nu * c_eo
    Pv = scale * q
    rel_mc = float(np.hypot(yMe / yMt, snu / nu))
    rel_model = float(np.sqrt(max(float(np.ravel(J @ cov @ J.T)[0]), 0.0))) / q if (J is not None and J.size and q) else 0.0
    sP = abs(Pv) * np.hypot(rel_mc, rel_model)
    num = yE - Pv
    return dict(P=Pv, P_err=sP, num=num, pull=num / np.sqrt(yEe ** 2 + sP ** 2), q=q, rel_mc=rel_mc, rel_model=rel_model, scale=scale)


def test_yields(X, GT, kkey, wd, wm, tails, kpe, kpm, weighted, nt):
    D, M = X["D"], X["M"]
    even = D.parity.to_numpy() == 0
    wde = np.where(even, wd, 0.0)
    kte, yte = yd(X, GT, "even", wde, tails, kpe, weighted, kkey)
    ktm, ytm = yd(X, GT, "mc", wm, tails, kpm, True, kkey, sample="M")
    yE = np.full((nt, 5), np.nan)
    yE[kte.astype(int)] = yte
    yMt = np.full((nt, 5), np.nan)
    yMt[ktm.astype(int)] = ytm
    return yE, yMt


def predict(nt, Yt, PTp, wm, N, F, c_eo, preds, G):
    """predictions of every model for the even test regions; preds(t): name -> (model, x, cov) or None (S = 1)."""
    yE, yMt = Yt
    PTp.M2 = np.ones(len(PTp.gap))
    tk = np.arange(nt)
    nuT, snuT, idxT, wT = C.nu_of2(PTp, tk, wm, N, 0, F)
    nu1, snu1, _, w1 = C.nu_of2(PTp, tk, wm, N, 0, np.ones(C.NKB))
    rows = []
    for t in range(nt):
        row = dict(task=t, yE=yE[t, 0], yE_err=yE[t, 1], yM=yMt[t, 0])
        for name, pr in preds(t).items():
            if pr is None:
                res = pull_row(yE[t, 0], yE[t, 1], yMt[t, 0], yMt[t, 1], nu1[t], snu1[t], 1.0, None, None, c_eo)
            else:
                mdl, x, cov = pr

                def QT(xx, t=t, mdl=mdl):
                    Q, _ = C.Q_of2(mdl, PTp, xx, wT, idxT, nt, G)
                    return Q[t:t + 1]
                q, J = C1.grad(QT, np.asarray(x, float))
                res = pull_row(yE[t, 0], yE[t, 1], yMt[t, 0], yMt[t, 1], nuT[t], snuT[t], float(q[0]), J, cov, c_eo)
            row.update({f"{name}_{k}": v for k, v in res.items()})
        rows.append(row)
    return rows


def merge(rows, rows_sat):
    for a, s in zip(rows, rows_sat):
        a.update({k.replace("model_", "model_sat_", 1): v for k, v in s.items() if k.startswith("model_")})
    return rows


def tasks(X, b, wd, wm, tails, G, weighted):
    D, M = X["D"], X["M"]
    odd = D.parity.to_numpy() == 1
    EV = X["EV"]
    we = C1.poisson_w(EV["fcode"], EV["ev"], b, 1) * EV["w"]
    c_eo = we[EV["parity"] == 0].sum() / we[EV["parity"] == 1].sum()
    kpo = K21.parent_k21(D[odd], wd[odd], tails, weighted)
    kpe = K21.parent_k21(D[~odd], wd[~odd], tails, weighted)
    kpm = K21.parent_k21(M, wm, tails, True)
    No = K21.normalisation21(D, M, wd, wm, tails, kpo, kpm, weighted, C.NKB, sel_d=odd)
    YI = iso_yields(X, "odd", "mc", wd, wm, tails, kpo, kpm, weighted)
    YIlo = iso_yields(X, "odd_lo", "mc_lo", wd, wm, tails, kpo, kpm, weighted)
    iso_o, iso_os, iso_lo = iso_fit(YI, X["PI"], wm), iso_fit(YI, X["PIs"], wm), iso_fit(YIlo, X["PIlo"], wm)
    b1lo = iso_lo["beta1"]
    T = dict(c_eo=c_eo, N_odd=No, beta1_odd=iso_o["beta1"], beta1_odd_sat=iso_os["beta1"], beta1_odd_lo=b1lo, beta1_odd_err=iso_o["beta1_err"],
             beta1_odd_sat_err=iso_os["beta1_err"], beta1_odd_lo_err=iso_lo["beta1_err"])
    # shared yields
    kd_, yo = yd(X, "G4", "odd", wd, tails, kpo, weighted, K21.kk_main)
    km_, ym = yd(X, "G4", "mc", wm, tails, kpm, True, K21.kk_main, sample="M")
    keys, yDa, yMa = align(kd_, yo, km_, ym)
    gk, dbk, ebk, _ = C1.unkey(keys)
    d0hi = np.array([C1.D0E[int(g)][int(db) + 1] for g, db in zip(gk, dbk)])
    Yin = test_yields(X, "GT", KK_IN, wd, wm, tails, kpe, kpm, weighted, len(TASKS_IN))
    Ypt = test_yields(X, "GPT", KK_PT, wd, wm, tails, kpe, kpm, weighted, len(PT_TASKS))
    Ylogo = test_yields(X, "GLT", KK_LOGO, wd, wm, tails, kpe, kpm, weighted, len(LOGO_TASKS))
    kdc, yc = yd(X, "GPc", "odd", wd, tails, kpo, weighted, K21.kk_main)
    kmc, ymc = yd(X, "GPc", "mc", wm, tails, kpm, True, K21.kk_main, sample="M")
    kc, ycD, ycM = align(kdc, yc, kmc, ymc)
    out = {}
    for var in ("nom", "sat"):
        sat = var == "sat"
        sfx = "s" if sat else ""
        P = X["P4s"] if sat else X["P4"]
        P.M2 = np.ones(len(P.gap))
        b1o = iso_os["beta1"] if sat else iso_o["beta1"]
        Fo = C.fref(P, wm, b1o)
        nu, snu, idx, w = C.nu_of2(P, keys, wm, No, 0, Fo)
        r, e, use = ratio_obs(yDa, yMa, nu)
        logo = {}
        for g in (1, 2, 3):
            mdl = C.RampModel2(beta1=b1o, gaps=(g,))
            f = C.fit_cells2(mdl, P, w, idx, r, e, use & (gk == g), G=G)
            _, dl, ls, _ = mdl.unpack(f["x"])
            nm = mdl.names()
            sd = np.sqrt(np.diag(f["cov"]))
            logo[g] = dict(delta=float(dl[g]), lns=float(ls[g]), sdelta=float(sd[nm.index(f"delta[{g}]")]), slns=float(sd[nm.index(f"lns[{g}]")]),
                           chi2=f["chi2"], ndf=f["ndf"], x=f["x"], cov=f["cov"], names=nm)
        pri = {g: (float(np.sqrt(np.mean([logo[j]["delta"] ** 2 + logo[j]["sdelta"] ** 2 for j in (1, 2, 3) if j != g]))),
                   float(np.sqrt(np.mean([logo[j]["lns"] ** 2 + logo[j]["slns"] ** 2 for j in (1, 2, 3) if j != g])))) for g in (1, 2, 3)}
        # ---- inner |d0| tasks
        fitsB = {}
        for (g, (lo, hi)) in sorted({(t[0], tuple(t[1])) for t in TASKS_IN}):
            cal = use & (gk == g) & (d0hi <= lo + 1e-9)
            mdl = C.RampModel2(beta1=b1o, gaps=(g,), priors={g: pri[g]})
            f = C.fit_cells2(mdl, P, w, idx, r, e, cal, G=G)
            fitsB[(g, lo)] = dict(model=(mdl, f["x"], f["cov"]), chi2=f["chi2"], ndf=f["ndf"], ncal=int(cal.sum()))
            if not sat:
                cst = C.RampModel2(beta1=b1o, gaps=(g,), const=True, fix_A1=False)
                fc = C.fit_cells2(cst, P, w, idx, r, e, cal, G=G)
                fitsB[(g, lo)]["const"] = (cst, fc["x"], fc["cov"])

        def preds_in(t, fitsB=fitsB, sat=sat):
            g, (lo, _), _ = TASKS_IN[t]
            fb = fitsB[(g, lo)]
            return dict(model=fb["model"]) if sat else dict(model=fb["model"], const=fb["const"], none=None)
        rows_in = predict(len(TASKS_IN), Yin, X["PT" + sfx], wm, No, Fo, c_eo, preds_in, G)
        # ---- pT tasks
        Flo = C.fref(P, wm, b1lo)
        PPc = X["PPc" + sfx]
        PPc.M2 = np.ones(len(PPc.gap))
        nuc, _, idxc, wcc = C.nu_of2(PPc, kc, wm, No, 0, Flo)
        rc, ec, usec = ratio_obs(ycD, ycM, nuc)
        mdl = C.BinnedModel2(beta1=b1lo)
        fp = C.fit_cells2(mdl, PPc, wcc, idxc, rc, ec, usec, G=G)
        pt_fit = dict(model=lite(fp, mdl.names()), n_cells=int(usec.sum()))
        if sat:
            rows_pt = predict(len(PT_TASKS), Ypt, X["PPTs"], wm, No, Flo, c_eo, lambda t: dict(model=(mdl, fp["x"], fp["cov"])), G)
        else:
            cst = C.BinnedModel2(with_beta=False)
            fpc = C.fit_cells2(cst, PPc, wcc, idxc, rc, ec, usec, G=G)
            pt_fit["const"] = lite(fpc, cst.names())
            rows_pt = predict(len(PT_TASKS), Ypt, X["PPT"], wm, No, Flo, c_eo,
                              lambda t: dict(model=(mdl, fp["x"], fp["cov"]), const=(cst, fpc["x"], fpc["cov"]), none=None), G)
        # ---- leave-one-gap-out tasks
        tm = {}
        for k in (1, 2, 3):
            src = [(j, C.RampModel2(beta1=b1o, gaps=(j,))) for j in LOGO_SRC[k]]
            x = np.concatenate([logo[j]["x"] for j in LOGO_SRC[k]])
            cov = block_diag(*[logo[j]["cov"] for j in LOGO_SRC[k]])
            tm[k] = dict(model=(C.TransferModel(k, src), x, cov)) if sat else \
                dict(model=(C.TransferModel(k, src), x, cov), const=(C.TransferModel(k, src, const=True), x, cov), none=None)
        rows_logo = predict(len(LOGO_TASKS), Ylogo, X["PLT" + sfx], wm, No, Fo, c_eo, lambda t: tm[LOGO_TASKS[t][0]], G)
        for g in logo:
            logo[g].pop("cov")
        out[var] = dict(inner=rows_in, pt=rows_pt, logo_tasks=rows_logo, logo=logo, priors=pri, pt_fit=pt_fit,
                        inner_fits={f"{g}_{lo}": dict(chi2=v["chi2"], ndf=v["ndf"], ncal=v["ncal"], x=v["model"][1]) for (g, lo), v in fitsB.items()})
    for cls in ("inner", "pt", "logo_tasks"):
        T[cls] = merge(out["nom"][cls], out["sat"][cls])
    for rr in T["inner"]:
        g, (lo, hi), eta = TASKS_IN[rr["task"]]
        rr.update(gap=g, B=lo, B_next=hi, eta=eta)
    for rr in T["pt"]:
        g, eta, s = PT_TASKS[rr["task"]]
        rr.update(gap=g, eta=eta, d0split=s)
    for rr in T["logo_tasks"]:
        k, eta = LOGO_TASKS[rr["task"]]
        rr.update(gap=k, eta=eta)
    T.update(logo=out["nom"]["logo"], priors=out["nom"]["priors"], pt_fit=out["nom"]["pt_fit"], inner_fits=out["nom"]["inner_fits"],
             sat=dict(logo=out["sat"]["logo"], priors=out["sat"]["priors"], pt_fit=out["sat"]["pt_fit"], inner_fits=out["sat"]["inner_fits"]))
    return T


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
    with ProcessPoolExecutor(procs) as ex:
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
