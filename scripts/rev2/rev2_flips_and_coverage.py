"""Reproduce the review's track and event denominators and coverage grid."""
from rev2_common import ROOT, R1, OUT, read, save
import numpy as np
import pandas as pd

REGIONS = ("R1u", "R1", "R2", "R3", "R4", "R5")
TAGS = ("lgbm", "part")
GRID = ROOT / "outputs/stage1/coverage.json"


def share(weights, selected, domain=None):
    denominator = weights.sum() if domain is None else weights[domain].sum()
    return float(100 * weights[selected].sum() / denominator)


def tracks(mass):
    jets, legs = [], []
    for folder in sorted((ROOT / "data/stage1b/jets/sig").iterdir()):
        if not (folder / "info.json").is_file():
            continue
        j = pd.read_parquet(folder / "jets.parquet", columns=["jet", "event", "run", "lumi", "recid", "mS", "ctau", "split"])
        j = j[(j.mS == mass) & (j.split == "eval")]
        if j.empty:
            continue
        t = pd.read_parquet(folder / "tracks.parquet", columns=["jet", "rank", "r", "pt", "dxy_true", "pt_true", "matched"])
        t = t[t.jet.isin(j.jet)].copy()
        t["gid"] = t.jet.map(pd.Series(np.arange(len(j)) + sum(map(len, jets)), index=j.jet))
        jets.append(j)
        legs.append(t)
    return pd.concat(jets, ignore_index=True), pd.concat(legs).sort_values(["gid", "rank"], kind="stable")


def signal(mass):
    j, x = tracks(mass)
    with np.load(R1 / f"flips_m{mass}.npz", allow_pickle=False) as archive:
        z = dict(archive)
    for col, key in (("gid", "gid"), ("rank", "rank"), ("pt", "pt_reco"), ("pt_true", "pt_true"), ("matched", "matched")):
        np.testing.assert_allclose(x[col], z[key], rtol=1e-6, equal_nan=True)
    gid, reg, w = z["gid"], z["reg"], z["w_jet"]
    wt = w[gid]
    matched = reg > 0
    np.testing.assert_array_equal(matched, z["matched"])
    event = pd.factorize(pd.MultiIndex.from_frame(j[["recid", "run", "lumi", "event"]]))[0]
    r, d0, pt = x.r.to_numpy(float), abs(x.dxy_true.to_numpy(float)), x.pt_true.to_numpy(float)
    r5, r1 = reg == 5, reg == 1
    inner = r1 & (r >= .5) & (r < 4.4) & (pt >= 1) & (pt * d0 <= (.206 + .0057*r)*r)
    soft = z["pt_reco"] < 1
    masks = {name: reg == i for i, name in enumerate(REGIONS)}
    masks.update(hard_displaced=(reg >= 2) & (z["pt_reco"] >= 4), soft=soft, R1_plus_R1u=reg < 2)
    flip = {t: wt * np.abs(z[f"D_{t}"]).mean(0) for t in TAGS}
    denominators = {label: domain for label, domain in
                    (("all_tracks", np.ones(len(wt), bool)), ("truth_matched_only", matched))}
    result = dict(n_jet=len(j), n_event=int(event.max()+1), n_track=len(x))
    result["R5_denominator"] = {
        key: dict(track_pct=share(wt, r5, domain), **{t: share(flip[t], r5, domain) for t in TAGS})
        for key, domain in denominators.items()}
    result["net"] = {}
    for t in TAGS:
        signed = wt * z[f"D_{t}"].mean(0)
        F = (z[f"F0_{t}"] @ w).mean()
        result["net"][t] = dict(total_coefficient=float(100*signed.sum()/F), groups={
            k: dict(coefficient=float(100*signed[m].sum()/F), net_share_pct=share(signed, m))
            for k, m in masks.items()})
    result["views"] = {}
    for view, ok in (("all", denominators["all_tracks"]), ("ct10", j.ctau.to_numpy()[gid] == 10),
                     ("ct100", j.ctau.to_numpy()[gid] == 100)):
        result["views"][view] = dict(
            regions={k: dict(track_pct=share(wt, masks[k] & ok, ok),
                             **{t: share(flip[t], masks[k] & ok, ok) for t in TAGS}) for k in REGIONS},
            inner_reach={t: dict(all_flip_pct=share(flip[t], inner & ok, ok),
                                 R1_flip_pct=share(flip[t], inner & ok, r1 & ok)) for t in TAGS})
        for k in REGIONS:
            row = result["views"][view]["regions"][k]
            for t, term in flip.items():
                residual = term[ok]*(masks[k][ok]-row[t]/100)
                clustered = np.bincount(event[gid][ok], weights=residual)
                row[t+"_event_sd_pp"] = float(100*np.linalg.norm(clustered)/term[ok].sum())
    result["R5_pt"] = {}
    for kind, momentum in (("truth", pt), ("reco", z["pt_reco"])):
        result["R5_pt"][kind] = {
            k: {t: dict(all_flip_pct=share(flip[t], r5 & sel), R5_flip_pct=share(flip[t], r5 & sel, r5))
                for t in TAGS}
            for k, sel in (("lt1", momentum < 1), ("1_to_4", (momentum >= 1) & (momentum < 4)), ("ge4", momentum >= 4))}
    result["abs_sim_weight_R5"] = {t: share(abs(flip[t]), r5) for t in TAGS}
    result["signal_event_sd_pp"] = {}
    for t, term in flip.items():
        ratio = term[r5].sum() / term.sum()
        cluster = np.bincount(event[gid], weights=(r5-ratio)*term)
        result["signal_event_sd_pp"][t] = float(100*np.linalg.norm(cluster)/term.sum())
    return result, ((r, d0, pt), np.isin(reg, [2, 3, 5]), r5, dict(track=wt, **flip))


def grid_audit(samples):
    df = pd.read_parquet(ROOT / "data/stage1/ks_data.parquet", columns=[
        "golden", "tag", "mass", "r", "dxy1", "dxy2", "pt1", "pt2", "run", "lumi", "event"])
    df = df[df.golden & (df.tag == "sel10")]
    dm = abs(df.mass.to_numpy() - .497611)
    w = np.where(dm < .025, 1., np.where((dm > .035) & (dm < .060), -1., 0.))
    df, w = df[w != 0], w[w != 0]
    evt = pd.factorize(pd.MultiIndex.from_frame(df[["run", "lumi", "event"]]))[0]
    leg = (np.tile(df.r.to_numpy(float), 2), abs(np.r_[df.dxy1, df.dxy2]), np.r_[df.pt1, df.pt2])
    w = np.tile(w, 2)
    source = read(GRID)["grid"]
    original = tuple(np.asarray(source[key], float) for key in ("r", "d0", "pt"))

    def shift(e):
        return np.r_[max(0., (3*e[0]-e[1])/2), (e[1:]+e[:-1])/2, (3*e[-1]-e[-2])/2]

    scan, bootstrap = {}, {}
    for name, edges in (("original", original), ("half_shift", tuple(map(shift, original)))):
        shape = tuple(len(e)-1 for e in edges)

        def loc(xyz):
            inds = [np.searchsorted(e, x, side="right")-1 for e, x in zip(edges, xyz)]
            ok2 = (inds[0] >= 0) & (inds[0] < shape[0]) & (inds[1] >= 0) & (inds[1] < shape[1])
            ok3 = ok2 & (inds[2] >= 0) & (inds[2] < shape[2])
            return (*(np.ravel_multi_index(inds[:n], shape[:n], mode="clip") for n in (2, 3)), ok2, ok3)

        i, j, ok2, ok3 = loc(leg)

        def hist(weight):
            return (np.bincount(i[ok2], weights=weight[ok2], minlength=np.prod(shape[:2])),
                    np.bincount(j[ok3], weights=weight[ok3], minlength=np.prod(shape)))

        h2, h3 = hist(w)
        points = {}
        if name == "original":
            with np.load(ROOT / "outputs/stage1/coverage_grids.npz") as frozen:
                np.testing.assert_array_equal(h2, frozen["H2_sel10"].ravel())
                np.testing.assert_array_equal(h3, frozen["H3_sel10"].ravel())
        for mass, (xyz, mid, r5, terms) in samples.items():
            a, b, _, inside = loc(xyz)
            in_grid = mid & inside
            if name == "original":
                np.testing.assert_array_equal(r5, in_grid & (h2[a] >= 10) & (h3[b] >= 10))
            points[mass] = (a[in_grid], b[in_grid], {k: 100*v[in_grid]/v.sum() for k, v in terms.items()})

        def shares(h2, h3, occ):
            return {m: {k: float(v[(h2[a] >= occ) & (h3[b] >= occ)].sum()) for k, v in terms.items()}
                    for m, (a, b, terms) in points.items()}

        scan[name] = {str(occ): shares(h2, h3, occ) for occ in (5, 10, 20, 30)}
        if name == "original":
            rng = np.random.default_rng(20261226)
            draws = [shares(*hist(w * np.tile(rng.poisson(1., evt.max()+1)[evt], 2)), 10) for _ in range(100)]
            for mass in samples:
                bootstrap[mass] = {k: dict(mean=float(np.mean(a)), sd_pp=float(np.std(a, ddof=1)))
                                   for k in ("track", *TAGS) if (a := [row[mass][k] for row in draws])}
    envelopes = {}
    for m in samples:
        envelopes[m] = {}
        for k in ("track", *TAGS):
            values = [row[m][k] for kind in scan.values() for row in kind.values()]
            envelopes[m][k] = dict(low=min(values), high=max(values))
    return dict(n_candidates=len(df), n_events=int(evt.max()+1), n_boot=100,
                comparisons=scan, envelopes=envelopes, control_poisson=bootstrap)


def main():
    results = {str(m): signal(m) for m in (40, 15)}
    save(OUT / "rev2_flips_coverage.json", dict(
        masses={m: pair[0] for m, pair in results.items()},
        robustness=grid_audit({m: pair[1] for m, pair in results.items()}),
        inner_note="Truth kinematic screen. A pair, reconstruction and calibration have additional requirements."))


if __name__ == "__main__":
    main()
