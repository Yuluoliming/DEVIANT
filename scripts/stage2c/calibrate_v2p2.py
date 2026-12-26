"""Stage 2C K_S0 calibration v2p2 (configs/stage2c_rules.json 'calibration_v2p2', frozen 2026-12-17 15:56:56).

Imports scripts/stage2/calibrate_v2p1.py unchanged (parent k, normalisation, isotropy beta_1, binned fits, joint spatial maps,
close-pair / density ratios, holdout tasks) and replaces only
  (a) the template table   'spec' below (v2.1 used LO thirds {0,1})
  (b) the variant list     unbounded 'nom' (stress test) and bounded p in {3, 4, 5, 6, 8} GeV: l_p = min(ln(pT/2), ln(p/2)), every
                           p with its own isotropy beta_1, F_ref, binned fit, joint map (2 iterations), close-pair / density ratios
                           and (b = 0) sideband refit.  p = 4 is identical to the v2.1 'saturated' variant.
  (c) the closure samples  P = LO 60-file thirds {0,1}; Q = 40 new files (spread rule); R = the other 140 new files
spec:  main        data vs  thirds{0,1} + 180 new files
       t01 t02 t12 t012   data vs LO 60-file thirds (template-sensitivity table; t01 = v2.1)
       null / swap closure (D = P, M = Q + R) / (D = Q, M = P + R)
Replica kinds: b = 0 nominal; 1..200 data + template Poisson; 201..250 data-only Poisson; 251..300 template-only Poisson.
python scripts/stage2c/calibrate_v2p2.py --spec main --replicas 0-201 --procs 20 [--variants nom,4]
  -> data/stage2c/replicas/<spec>_<b>.pkl"""
import copy
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import calibrate_v2p1 as CV          # noqa: E402  (frozen Stage 2A v2.1 code, imported unchanged)
from deviant.frozen import load_frozen   # noqa: E402
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP                     # noqa: E402

C, C1, K21, CO = CV.C, CV.C1, CV.K21, CV.CO
RULES = load_frozen(ROOT / "configs" / "stage2c_rules.json")
DAT = ROOT / "data" / "stage2c"
OUTD = PP.RD
P_SCAN = (3, 4, 5, 6, 8)
FULL = ("nom", 4)
CTX = {}


# ------------------------------------------------------------------------------------------------ samples
def closure_files():
    """(Q, R) file keys of the new sample: Q = 40 of the 180 by the spread rule on the name-sorted list."""
    man = load_frozen(ROOT / "configs" / "manifests" / "stage2c_dy_ks_extra.json")
    names = sorted(f["name"] for f in man["files"])
    n, k = len(names), 40
    q = {names[int(round((i + 0.5) * n / k - 0.5))] for i in range(k)}
    key = lambda nm: f"dy_lo_mlm_ks2c__{nm[:8]}"   # noqa: E731
    return sorted(key(x) for x in q), sorted(key(x) for x in names if x not in q)


def ks_table(name):
    if name == "t01":
        T = pd.read_parquet(ROOT / "data" / "stage2" / "ks_mc01.parquet")
        assert T.third.isin([0, 1]).all()
    elif name == "t2":
        T = pd.read_parquet(DAT / "ks_mc2.parquet")
        assert (T.third == 2).all()
    elif name == "new":
        T = pd.read_parquet(PP.NEW)
        assert T.file.str.startswith("dy_lo_mlm_ks2c__").all()
    else:
        raise ValueError(name)
    return T


def templates(spec):
    if spec == "main":
        return pd.concat([ks_table("t01"), ks_table("new")], ignore_index=True)
    if spec in ("t01", "t02", "t12", "t012"):
        th = [int(c) for c in spec[1:]]
        parts = [ks_table("t01")]
        if 2 in th:
            parts.append(ks_table("t2"))
        T = pd.concat(parts, ignore_index=True)
        T = T[T.third.isin(th)]
        assert set(T.third.unique()) == set(th)
        return T.reset_index(drop=True)
    raise ValueError(spec)


def mc_events(files_or_thirds):
    """event table (fcode, ev, parity, PU weight) of MC pseudo-data for the holdout-task even/odd normalisation."""
    ev = []
    if files_or_thirds == "P":
        man = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
        for f in man["files"]:
            if f["dataset"] == "dy_lo_mlm" and f["job"] == "skim_v2":
                e = pd.read_parquet(ROOT / f["out"] / "events.parquet", columns=["ev", "event", "third", "weight", "ngoodpv"],
                                    filters=[("third", "in", [0, 1])])
                e["fcode"] = np.uint64(zlib.crc32(f"{f['dataset']}__{Path(f['out']).name}".encode()))
                ev.append(e)
    else:
        for key in files_or_thirds:
            e = pd.read_parquet(DAT / "ks_skims" / key.split("__")[1] / "events.parquet", columns=["ev", "event", "third", "weight", "ngoodpv"])
            e["fcode"] = np.uint64(zlib.crc32(key.encode()))
            ev.append(e)
    E = pd.concat(ev, ignore_index=True)
    return dict(fcode=E.fcode.to_numpy().astype(np.uint64), ev=E.ev.to_numpy(), parity=(E.event.to_numpy() % 2).astype(np.int8),
                w=CV.pu_weights(E))


def data_events():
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
    return dict(fcode=E.fcode.to_numpy().astype(np.uint64), ev=E.ev.to_numpy(), parity=(E.event.to_numpy() % 2).astype(np.int8),
                w=np.ones(len(E)))


def prep_mc(T):
    T = C.prep2(T)
    T["wpu"] = CV.pu_weights(T)
    return T.reset_index(drop=True)


def pseudo(D):
    """closure pseudo-data: run blocks from the frozen run shares by hash, weight = PU weight (truth S = 1)."""
    u = CO.uniform("run", D.fcode.to_numpy().astype(np.int64), D.ev.to_numpy().astype(np.int64))
    D["srun"] = np.searchsorted(np.cumsum(CV.RUN_SHARES)[:-1], u, side="right").astype(np.int64)
    D["wdat"] = D.wpu.to_numpy()
    return D


def samples(spec):
    """(D, M, closure, EV)"""
    if spec in ("null", "swap", "toy"):
        Q, R = closure_files()
        P_ = prep_mc(ks_table("t01"))
        N_ = prep_mc(ks_table("new"))
        if PP.DEV:   # shake-down only: the partial new table holds a few files
            have = set(N_.file.unique())
            Q, R = [k for k in Q if k in have] or sorted(have)[:1], [k for k in R if k in have]
        inQ = N_.file.isin(Q).to_numpy()
        if spec in ("null", "toy"):
            D, M, EV = P_, N_, mc_events("P")
        else:
            D, M, EV = N_[inQ].reset_index(drop=True), pd.concat([P_, N_[~inQ]], ignore_index=True), mc_events(Q)
        return pseudo(D.copy()), M, True, EV
    D = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
    D = C.prep2(D[D.golden & (D.tag == "sel10")])
    D["wdat"] = 1.0
    return D.reset_index(drop=True), prep_mc(templates(spec)), False, data_events()


# ------------------------------------------------------------------------------------------------ context
def cap_view(P, p):
    """copy of a PairSet2 with legs l = min(l, ln(p / 2)) and its own M2 (p = None: unbounded)."""
    Q = copy.copy(P)
    if p is not None:
        Q.leg = {k: dict(v, lpt=np.minimum(v["lpt"], np.log(p / 2.0))) for k, v in P.leg.items()}
    Q.sat = p is not None
    Q.M2 = np.ones(len(P.gap))
    return Q


def build_ctx(D, M, spec, closure, EV, variants):
    """calibrate_v2p1.setup() after the samples are defined (same groups and pair sets), plus the bounded views."""
    X = dict(kind=spec, closure=closure, D=D, M=M, EV=EV)
    kD, kM = C1.main_cell(D), C1.main_cell(M)
    par = D.parity.to_numpy()
    odd, even = par == 1, par == 0
    refD, refM = D.ref.to_numpy(), M.ref.to_numpy()
    X["G4"] = dict(all=C1.Groups(kD), mc=C1.Groups(kM), odd=C1.Groups(np.where(odd, kD, -1)))
    X["P4"] = C.PairSet2(M, kM)
    iD = D.kb.to_numpy() * 10 + D.zb.to_numpy()
    iM = M.kb.to_numpy() * 10 + M.zb.to_numpy()
    loD, loM = D.ptmax.to_numpy() < 4.0, M.ptmax.to_numpy() < 4.0
    X["GI"] = dict(all=C1.Groups(np.where(refD, iD, -1)), odd=C1.Groups(np.where(refD & odd, iD, -1)),
                   odd_lo=C1.Groups(np.where(refD & odd & loD, iD, -1)), mc=C1.Groups(np.where(refM, iM, -1)),
                   mc_lo=C1.Groups(np.where(refM & loM, iM, -1)))
    X["PI"] = C.PairSet2(M, np.where(refM, iM, -1))
    X["PIlo"] = C.PairSet2(M, np.where(refM & loM, iM, -1))
    tD, tM = np.full(len(D), -1), np.full(len(M), -1)
    for t, (g, (lo, hi), e) in enumerate(CV.TASKS_IN):
        tD[(D.gap == g) & (D.eba == e) & (D.d0a >= lo) & (D.d0a < hi) & even] = t
        tM[(M.gap == g) & (M.eba == e) & (M.d0a >= lo) & (M.d0a < hi)] = t
    X["GT"] = dict(even=C1.Groups(tD), mc=C1.Groups(tM))
    X["PT"] = C.PairSet2(M, tM)
    X["GPc"] = dict(odd=C1.Groups(np.where(odd & ~refD & loD, kD, -1)), mc=C1.Groups(np.where(~refM & loM, kM, -1)))
    X["PPc"] = C.PairSet2(M, np.where(~refM & loM, kM, -1))

    def pt_tid(S, sel):
        t = np.full(len(S), -1)
        g, e, d0, pa = S.gap.to_numpy(), S.eba.to_numpy(), S.d0a.to_numpy(), S.pta.to_numpy()
        for i, (tg, te, ts) in enumerate(CV.PT_TASKS):
            m = sel & (g == tg) & (e == te) & (pa >= 4.0) & ~S.ref.to_numpy()
            if ts >= 0:
                m &= (d0 < 1.0) if ts == 0 else (d0 >= 1.0)
            t[m] = i
        return t
    X["GPT"] = dict(even=C1.Groups(pt_tid(D, even)), mc=C1.Groups(pt_tid(M, np.ones(len(M), bool))))
    X["PPT"] = C.PairSet2(M, pt_tid(M, np.ones(len(M), bool)))

    def logo_tid(S, sel):
        t = np.full(len(S), -1)
        for i, (k, e) in enumerate(CV.LOGO_TASKS):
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
    # variant views: V[v][name]; 'nom' = the nominal sets themselves (own M2 per use as in v2.1)
    names = ("P4", "PI", "PT", "PPc", "PPT", "PLT", "PS", "PR", "PN", "PNref")
    X["V"] = {}
    for v in variants:
        X["V"][v] = {n: (X[n] if v == "nom" else cap_view(X[n], float(v))) for n in names}
    # calibrate_v2p1.tasks() reads the 's' views as the saturated variant: p = 4 GeV (identical definition)
    p4 = X["V"].get(4) or {n: cap_view(X[n], 4.0) for n in names}
    for n in ("P4", "PI", "PT", "PPc", "PPT", "PLT", "PS", "PR", "PN", "PNref"):
        X[n + "s"] = p4[n]
    return X


def setup(spec, variants, toy=None):
    key = (spec, tuple(variants), None if toy is None else toy.get("id"))
    if CTX.get("key") == key:
        return CTX
    if CTX.get("base_key") != (spec, tuple(variants)):
        CTX.clear()
        D, M, closure, EV = samples(spec)
        CTX.update(build_ctx(D, M, spec, closure, EV, variants))
        CTX["base_key"] = (spec, tuple(variants))
        CTX["wdat0"] = CTX["D"].wdat.to_numpy().copy()
    CTX["D"]["wdat"] = CTX["wdat0"] * (1.0 if toy is None else np.asarray(toy["pair_weight"], float))
    CTX["key"] = key
    return CTX


# ------------------------------------------------------------------------------------------------ one replica
def vname(v):
    return "nom" if v == "nom" else f"p{int(v)}"


def drnd_v(X, Y, views, bmdl, xb, F, wm, N, G):
    """calibrate_v2p1.drnd() with explicit variant pair sets."""
    M = X["M"]
    out = {}
    for setname, ps in (("dr", "PR"), ("nd", "PN")):
        k2, a2, b2 = Y[setname]
        Pp = views[ps]
        Pp.M2 = np.ones(len(Pp.gap))
        nu2, _, idx2, w2 = C.nu_of2(Pp, k2, wm, N, 0, F)
        Q2, _ = C.Q_of2(bmdl, Pp, xb, w2, idx2, len(k2), G)
        r2, e2, _ = CV.ratio_obs(a2, b2, nu2 * Q2)
        nmean = np.bincount(idx2[idx2 >= 0], weights=(w2 * M.ndens.to_numpy()[Pp.idx])[idx2 >= 0], minlength=len(k2)) / \
            np.bincount(idx2[idx2 >= 0], weights=w2[idx2 >= 0], minlength=len(k2))
        out[setname] = dict(keys=k2, r=r2, e=e2, yD=a2[:, 0], yM=b2[:, 0], nmean=nmean)
    k3, a3, b3 = Y["nd_ref"]
    Pr = views["PNref"]
    Pr.M2 = np.ones(len(Pr.gap))
    nu3, _, idx3, w3 = C.nu_of2(Pr, k3, wm, N, 0, F)
    Q3, _ = C.Q_of2(bmdl, Pr, xb, w3, idx3, len(k3), G)
    r3, e3, _ = CV.ratio_obs(a3, b3, nu3 * Q3)
    nm3 = np.bincount(idx3[idx3 >= 0], weights=(w3 * M.ndens.to_numpy()[Pr.idx])[idx3 >= 0], minlength=len(k3)) / \
        np.bincount(idx3[idx3 >= 0], weights=w3[idx3 >= 0], minlength=len(k3))
    out["nd_ref"] = dict(keys=k3, r=r3, e=e3, yD=a3[:, 0], yM=b3[:, 0], nmean=nm3)
    return out


def weights(X, b, mode, toy=None):
    D, M = X["D"], X["M"]
    pd_, pm_ = b, b
    if mode == "data_only":
        pm_ = 0
    elif mode == "mc_only":
        pd_ = 0
    wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), pd_, 1) * D.wdat.to_numpy()
    wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), pm_, 2)
    if toy is not None:      # the toy's own independent realisation of both samples, then its bootstrap on top
        wd = wd * C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), toy["real"], 11)
        wm = wm * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), toy["real"], 12)
    return wd, wm


def replica(b, spec, variants, mode="both", do_tasks=None, toy=None, reduced=False):
    X = setup(spec, variants, toy)
    t0 = time.time()
    D, M = X["D"], X["M"]
    wd, wm = weights(X, b, mode, toy)
    weighted = b > 0 or X["closure"] or toy is not None
    rng = np.random.default_rng(10_000 + b)
    G = np.ones(4)
    if b > 0 and mode != "mc_only":
        G[2], G[3] = 1 + rng.normal() * C1.SIG_GREL[2], 1 + rng.normal() * C1.SIG_GREL[3]
    R = dict(replica=b, kind=spec, mode=mode, G=G.copy(), version="v2p2", variants=[vname(v) for v in variants], fits={}, iso={})
    tails = C1.tails_from(M, wm)
    kpd, kpm = K21.parent_k21(D, wd, tails, weighted), K21.parent_k21(M, wm, tails, True)
    R["kpar"] = dict(data=CV.kp_lite(kpd), mc=CV.kp_lite(kpm))
    N = K21.normalisation21(D, M, wd, wm, tails, kpd, kpm, weighted, C.NKB)
    R.update(N=N)
    YI = CV.iso_yields(X, "all", "mc", wd, wm, tails, kpd, kpm, weighted)
    kd_, yDall = CV.yd(X, "G4", "all", wd, tails, kpd, weighted, K21.kk_main)
    km_, yM = CV.yd(X, "G4", "mc", wm, tails, kpm, True, K21.kk_main, sample="M")
    keys, yDa, yMa = CV.align(kd_, yDall, km_, yM)
    kr, yrr = CV.yd(X, "GS", "refrun", wd, tails, kpd, weighted, K21.kk_mixed)
    share_run = np.zeros(4)
    share_run[kr.astype(int)] = yrr[:, 0] / np.nansum(yrr[:, 0])
    ksd, ysd = CV.yd(X, "GS", "data", wd, tails, kpd, weighted, K21.kk_spatial_data)
    ksm, ysm = CV.yd(X, "GS", "mc", wm, tails, kpm, True, K21.kk_spatial_mc, sample="M")
    Y = {}
    for setname, gs in (("dr", "GR"), ("nd", "GN")):
        kd2, yd2 = CV.yd(X, gs, "data", wd, tails, kpd, weighted, K21.kk_mixed)
        km2, ym2 = CV.yd(X, gs, "mc", wm, tails, kpm, True, K21.kk_mixed, sample="M")
        Y[setname] = CV.align(kd2, yd2, km2, ym2)
    kd3, yd3 = CV.yd(X, "GN", "dref", wd, tails, kpd, weighted, K21.kk_mixed)
    km3, ym3 = CV.yd(X, "GN", "mref", wm, tails, kpm, True, K21.kk_mixed, sample="M")
    Y["nd_ref"] = CV.align(kd3, yd3, km3, ym3)
    if b == 0 and not reduced:
        R["cells_yields"] = dict(keys=keys, yD=yDa, yM=yMa)
    for v in variants:
        V = X["V"][v]
        nm = vname(v)
        iso = CV.iso_fit(YI, V["PI"], wm)
        R["iso"][nm] = iso
        b1 = iso["beta1"]
        P = V["P4"]
        P.M2 = np.ones(len(P.gap))
        F = C.fref(P, wm, b1)
        nu, snu, idx, w = C.nu_of2(P, keys, wm, N, 0, F)
        r, e, use = CV.ratio_obs(yDa, yMa, nu)
        mdl = C.BinnedModel2(beta1=b1)
        f = C.fit_cells2(mdl, P, w, idx, r, e, use, G=G)
        for it in range(2):
            sp = CV.spatial_map(X, V["PS"], P, C.BinnedModel2(beta1=b1), f["x"], F, wm, N, G, ksd, ysd, ksm, ysm, share_run)
            f = C.fit_cells2(mdl, P, w, idx, r, e, use, G=G, x0=f["x"])
            sp[f"iter{it}"] = dict(M2_mean=float(np.mean(P.M2)), M2_sd=float(np.std(P.M2)))
        sp["share_run"] = share_run
        R[f"spatial_{nm}"] = sp
        R["fits"][nm] = CV.lite(f, mdl.names())
        R[f"F_{nm}"] = F
        R[f"drnd_{nm}"] = drnd_v(X, Y, V, C.BinnedModel2(beta1=b1), f["x"], F, wm, N, G)
        if b == 0 and not reduced:
            R.setdefault("cells", {})[nm] = dict(nu=nu, snu=snu, r=r, e=e, use=use)
            isb = CV.iso_fit(YI, V["PI"], wm, col=2)
            R["iso"][nm + "_sb"] = isb
            Fsb = C.fref(P, wm, isb["beta1"])
            nusb, _, idxsb, wsb = C.nu_of2(P, keys, wm, N, 2, Fsb)
            rsb, esb, usesb = CV.ratio_obs(yDa, yMa, nusb, col_y=2)
            msb = C.BinnedModel2(beta1=isb["beta1"])
            R["fits"][nm + "_sb"] = CV.lite(C.fit_cells2(msb, P, wsb, idxsb, rsb, esb, usesb, G=G), msb.names())
            if v in ("nom", 4):
                for rho in CV.RHO_GRID:
                    R["fits"][f"{nm}_rho{rho}"] = CV.lite(C.fit_cells2(mdl, P, w, idx, r, e, use, G=G, x0=f["x"], rho=rho), mdl.names())
    if (do_tasks if do_tasks is not None else (not reduced and not X["closure"])) and "nom" in variants:
        R["tasks"] = CV.tasks(X, b, wd, wm, tails, G, weighted)
    R["seconds"] = time.time() - t0
    return R


# ------------------------------------------------------------------------------------------------ driver
def mode_of(b):
    return "both" if b <= 200 else ("data_only" if b <= 250 else "mc_only")


def _job(b, spec, variants, tasks):
    return replica(b, spec, variants, mode_of(b), do_tasks=tasks)


def run(spec, reps, procs, variants, tasks=None, tag=None):
    OUTD.mkdir(parents=True, exist_ok=True)
    tag = tag or spec
    todo = [b for b in reps if not (OUTD / f"{tag}_{b:03d}.pkl").exists()]
    print(f"{tag}: {len(todo)} replicas to run, variants {variants}", flush=True)
    t0 = time.time()

    def save(R):
        p = OUTD / f"{tag}_{R['replica']:03d}.pkl"
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(R))
        tmp.replace(p)
    if procs <= 1:
        for b in todo:
            R = _job(b, spec, variants, tasks)
            save(R)
            print(f"{time.time() - t0:7.0f}s {tag} {b} {R['seconds']:.0f}s", flush=True)
        return
    with ProcessPoolExecutor(procs) as ex:
        futs = [ex.submit(_job, b, spec, variants, tasks) for b in todo]
        for fu in as_completed(futs):
            R = fu.result()
            save(R)
            print(f"{time.time() - t0:7.0f}s {tag} {R['replica']} {R['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv
    spec = a[a.index("--spec") + 1]
    lo, hi = (int(x) for x in a[a.index("--replicas") + 1].split("-"))
    procs = int(a[a.index("--procs") + 1]) if "--procs" in a else 1
    var = a[a.index("--variants") + 1].split(",") if "--variants" in a else ["nom", "3", "4", "5", "6", "8"]
    var = [v if v == "nom" else int(v) for v in var]
    tasks = None
    if "--no-tasks" in a:
        tasks = False
    tag = a[a.index("--tag") + 1] if "--tag" in a else None
    run(spec, range(lo, hi), procs, var, tasks, tag)
