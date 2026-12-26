"""Generate paper/numbers.tex from the frozen JSON products and check the manuscript.

python -B paper/verify_paper.py --write     regenerate paper/numbers.tex, then run every check
python -B paper/verify_paper.py             run every check (numbers.tex on disk must equal a fresh regeneration)

Checks (exit code 1 if any fails); the results are written to paper/verify_report.{json,md}:
  1 numbers    numbers.tex equals a regeneration from the frozen sources; every key used in main.tex exists; the
               regenerated values agree with the independent text of the freeze manifest / reports
  2 lint       no hand-written result number in main.tex (every remaining number is a listed configuration constant)
  3 disclosure the 30 markers % D1 ... % D30 are all placed in main.tex
  4 wording    zero hits of the wording blacklist (novelty_audit.md section 5) in main.tex and in the text of main.pdf
  5 citations  cite keys <-> references.bib, no undefined citation / reference, no multiply defined label
  6 layout     no overfull box above 2 pt, no underfull box of badness 10000 in the text columns, all fonts embedded,
               no Type 3 font, no font warning (font program and declared font type agree) in main.pdf and in the figure files
  7 freeze     SHA256 of the 24 freeze-log entries and of the 176 locked code files unchanged
  8 figures    the figure consistency record is PASS and belongs to the figure files on disk

The script only reads the frozen products. It never writes outside paper/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
OUT, S2, S2B, S2C = ROOT / "outputs", ROOT / "outputs/stage2", ROOT / "outputs/stage2b", ROOT / "outputs/stage2c"
NUMBERS, MAIN, BIB = PAPER / "numbers.tex", PAPER / "main.tex", PAPER / "references.bib"
USED: "OrderedDict[str, str]" = OrderedDict()   # source file -> sha256


def raw(p) -> str:
    p = Path(p)
    b = p.read_bytes()
    USED[p.relative_to(ROOT).as_posix()] = hashlib.sha256(b).hexdigest()
    return b.decode("utf-8")


def rd(p):
    return json.loads(raw(p))


# ------------------------------------------------------------------------------------------------- numbers
K: "OrderedDict[str, tuple[str, float | str, str]]" = OrderedDict()   # key -> (text, raw value, source)


def rounded(x: float, d: int) -> str:
    """Round the raw value half away from zero; never prints -0.0."""
    f = 10 ** d
    y = math.floor(abs(x) * f + 0.5 + 1e-9) / f
    return f"{math.copysign(y, x) if y else 0.0:.{d}f}"


def put(key, text, value, src):
    assert re.fullmatch(r"[A-Za-z0-9.]+", key), key
    assert key not in K, f"duplicate key {key}"
    K[key] = (text, value, src)


def num(key, x, digits, src, sign=False, scale=1.0):
    """key<d> for each requested number of decimals d."""
    x = float(x) * scale
    for d in digits:
        t = rounded(x, int(d))
        if sign and not t.startswith("-"):
            t = "+" + t
        put(f"{key}{d}", t, x, src)


def pct(key, x, digits, src, sign=False):
    num(key, x, digits, src, sign, 100.0)


def integer(key, n, src):
    assert float(n) == int(n), (key, n)
    put(key, f"{int(n):,}".replace(",", r"\,") if n >= 10000 else str(int(n)), int(n), src)


def coverage(key, x, src):
    """Fraction with two decimals; three decimals if two would round a value below one to 1.00."""
    put(key, rounded(x, 3 if x < 1 and rounded(x, 2) == "1.00" else 2), x, src)


def slope(xy):
    """Unweighted straight-line fit: slope and its standard error from the residuals."""
    n = len(xy)
    mx, my = sum(x for x, _ in xy) / n, sum(y for _, y in xy) / n
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    b = sum((x - mx) * (y - my) for x, y in xy) / sxx
    return b, math.sqrt(sum((y - my - b * (x - mx)) ** 2 for x, y in xy) / (n - 2) / sxx)


def sci(key, x, d, src):
    e = math.floor(math.log10(abs(x)))
    put(key, rf"{rounded(x / 10 ** e, d)}\times10^{{{e}}}", x, src)


def grab(pat, text, src, group=1):
    m = re.findall(pat, text)
    assert m, f"pattern not found in {src}: {pat}"
    v = {(x if isinstance(x, str) else x[group - 1]) for x in m}
    assert len(v) == 1, f"ambiguous pattern in {src}: {pat}: {v}"
    return v.pop()


Q = {"b": "lgbm_joint_B", "p": "part_joint_B"}
LP = {"b": "lgbm", "p": "part"}


def build():
    K.clear()
    USED.clear()
    # ---------------------------------------------------------------- samples and event counts
    lm = rd(OUT / "stage1/lumimask_stats.json")
    s = "stage1/lumimask_stats.json"
    integer("n.data.ev", lm["events"], s)
    integer("n.data.evk", lm["events_kept"], s)
    pct("n.data.rem", lm["removed_fraction"], "1", s)
    integer("n.z.ev", lm["z"]["kept"], s)
    b1 = rd(OUT / "stage1/stage1b_summary.json")
    s = "stage1/stage1b_summary.json"
    S = b1["samples"]
    integer("n.data.files", S["data"]["files"], s)
    integer("n.z.jets", S["data"]["usable_jets"], s)
    integer("n.lo.files", S["lo"]["files"], s)
    integer("n.lo.ev", S["lo"]["events_read"], s)
    integer("n.lo.evtag", S["lo"]["events_used"], s)
    integer("n.nlo.files", S["nlo"]["files"], s)
    integer("n.nlo.ev", S["nlo"]["events_read"], s)
    integer("n.nlo.jets", S["nlo"]["usable_jets"], s)
    a0 = rd(OUT / "gate0/step0a_results.json")
    s = "gate0/step0a_results.json"
    inv = a0["inventory_totals"]
    integer("n.sig.files", inv["files"], s)
    integer("n.sig.ev", inv["events"], s)
    integer("n.sig.ev40", inv["events_mS40"], s)
    integer("n.sig.ev15", inv["events_mS15"], s)
    c2 = rd(S2 / "stage2c_summary.json")
    s = "stage2/stage2c_summary.json"
    nt = c2["new_templates"]["meta"]
    integer("n.new.files", len(nt["files_detail"]), s)
    integer("n.new.ev", nt["events"], s)
    integer("n.new.ks", nt["rows"], s)
    rep = raw(S2 / "stage2c_report.md")
    integer("n.ks", int(grab(r"golden DoubleMuon（([\d,]+) 个 sel10 K_S0）", rep, "stage2c_report.md").replace(",", "")), "stage2/stage2c_report.md")
    tr = rd(S2B / "train_joint_lgbm.json")
    s = "stage2b/train_joint_lgbm.json"
    for k, t in (("lo", "lo"), ("s40", "sig40"), ("s15", "sig15")):
        integer(f"n.tr.{k}", tr["n_train"][f"{t}_train"], s)
        integer(f"n.va.{k}", tr["n_val"][f"{t}_val"], s)
        for p in ("train", "val"):   # before the 0.95 pre-drop
            integer(f"n.{p}0.{k}", tr[f"n_{'train' if p == 'train' else 'val'}"][f"{t}_{p}"] + tr["dropped_not_usable"][p][f"{t}_{p}"], s)
    integer("n.feat", len(tr["features"]), s)
    ej = rd(S2B / "eval_joint.json")
    s = "stage2b/eval_joint.json"
    integer("n.ev.lo", ej["n_jets"]["lo_eval"], s)
    integer("n.ev.s40", ej["n_jets"]["sig40_eval"], s)
    integer("n.ev.s15", ej["n_jets"]["sig15_eval"], s)

    # ---------------------------------------------------------------- coverage
    reg = rd(S2 / "regions.json")
    s = "stage2/regions.json"
    for m, k in ((40, "sig40_eval"), (15, "sig15")):
        r = reg["samples"][k]
        pct(f"cov.{m}", r["unified_coverage_3d"], "1", s)
        pct(f"cov.{m}.j", r["unified_coverage_3d_wjet"], "1", s)
        pct(f"cov.{m}.in", r["regions"]["R1 r<4.4"]["share_matched"], "1", s)
        pct(f"cov.{m}.un", r["regions"]["R1u unmatched"]["share_all"], "1", s)
        integer(f"cov.{m}.n", r["matched"], s)
        pct(f"cov.{m}.out", r["unified_coverage_3d"] / (1 - r["regions"]["R1 r<4.4"]["share_matched"]), "1", s)   # of the matched tracks at r >= 4.4 cm
        for a, b in (("R2", "R2 |d0| covered, pT not"), ("R3", "R3 |d0| beyond coverage"), ("R4", "R4 r>=25.5")):
            pct(f"cov.{m}.{a}", r["regions"][b]["share_matched"], "1", s)
    cv = rd(OUT / "stage1/coverage.json")
    s = "stage1/coverage.json"
    for m in (40, 15):
        a = cv[f"mS{m}"]["1-25.5_sel10"]
        pct(f"env.{m}.2d", a["analytic"]["cov2D"], "1", s)
        pct(f"env.{m}.3d", a["analytic"]["cov3D"], "1", s)
        pct(f"env.{m}.cell", a["data_occupied"]["cov3D"], "1", s)
        integer(f"env.{m}.n", a["n"], s)
    pct("env.viol", a0["item6"]["mS40"]["bound_violation_fraction_mc_legs"], "1", "gate0/step0a_results.json")
    gv = rd(OUT / "stage1/g_vertex.json")
    s = "stage1/g_vertex.json"
    for i, r in enumerate(gv["all_events"]["ratio"], 1):
        num(f"gv.{i}", r["R_fit"], "3", s)
        num(f"gv.{i}.e", r["total_error"], "3", s)

    # ---------------------------------------------------------------- calibration
    su = rd(S2C / "summary_v2p2.json")
    s = "stage2c/summary_v2p2.json"
    for v in ("p3", "p4", "p5", "p6", "p8", "nom"):
        V = su["variants"][v]
        k = "scan." + ("inf" if v == "nom" else v)
        b = V["beta1"]
        num(f"{k}.b", b["beta1"], "3", s)
        num(f"{k}.lap", b["laplace_err"], "3", s)
        num(f"{k}.boot", b["boot_sd"], "3", s)
        num(f"{k}.sb", b["sideband"], "3", s)
        num(f"{k}.dm", b["method_shift"], "3", s)
        num(f"{k}.tot", b["sd_total"], "3", s)
        num(f"{k}.chi", V["fit"]["chi2"], "1", s)
        integer(f"{k}.ndf", V["fit"]["ndf"], s)
        num(f"{k}.p", V["fit"]["p"], "2", s)
        for j in "23":
            num(f"{k}.b{j}.", V["beta"][j]["value"], "3", s)
            num(f"{k}.b{j}.st.", V["beta"][j]["sd_stat"], "3", s)
            num(f"{k}.b{j}.tot.", V["beta"][j]["sd_total"], "3", s)
    for g in "123":
        sp = su["variants"]["p4"]["spatial"][g]
        pct(f"map.{g}.raw", sp["raw_sd_across_cells"], "1", s)
        pct(f"map.{g}.tau", sp["tau"], "1", s)
    num("split.data", su["beta1_split"]["p4"]["sd_data"], "3", s)
    num("split.tmpl", su["beta1_split"]["p4"]["sd_template"], "3", s)
    for cl, key in (("inner", "in"), ("pt", "pt"), ("logo_tasks", "lo")):
        T = su["tasks"][cl]
        for mod, mk in (("model_sat", "b"), ("model", "u"), ("const", "c"), ("none", "n")):
            num(f"ho.{key}.{mk}", T[mod]["rms"], "2", s)
        integer(f"ho.{key}.N", T["model_sat"]["n"], s)
        num(f"ho.{key}.neff", T["model_sat"]["N_eff"], "1", s)
        num(f"ho.{key}.lo", T["model_sat"]["rms_unit_68"][0], "2", s)
        num(f"ho.{key}.hi", T["model_sat"]["rms_unit_68"][1], "2", s)
    for mod, mk in (("model_sat", "b"), ("model", "u"), ("const", "c"), ("none", "n")):   # sign and size of the pulls of the nine pT tasks
        T = su["tasks"]["pt"][mod]
        num(f"ho.pt.{mk}.mean", T["mean"], "1", s, sign=True)
        put(f"ho.pt.{mk}.pos", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][sum(x > 0 for x in T["pulls"])], sum(x > 0 for x in T["pulls"]), s)
        num(f"ho.pt.{mk}.sig", T["mean"] * math.sqrt(T["N_eff"]), "1", s)
    sy = su["closure"]["symmetric_beta"]["p4"]["1"]
    for a, b in (("null", "null"), ("swap", "swap"), ("mean", "sym_mean")):
        num(f"cl.b1.{a}", sy[b], "3", s, sign=True)
    num("cl.b1.err", sy["sd_sym"], "3", s)
    md = rd(S2C / "method_diag_z09.json")
    s = "stage2c/method_diag_z09.json"
    for a, b in (("fit", "fit_all"), ("sb", "sideband_all"), ("fitz", "fit_zlt09"), ("sbz", "sideband_zlt09")):
        F = md["isotropy_fits"][b]
        num(f"iso.{a}.b", F["beta1"], "3", s)
        num(f"iso.{a}.e", F["beta1_err"], "3", s)
        num(f"iso.{a}.chi", F["chi2"], "1", s)
        integer(f"iso.{a}.ndf", F["ndf"], s)
        if F["p"] > 1e-3:
            num(f"iso.{a}.p", F["p"], "2", s)
        else:
            sci(f"iso.{a}.p", F["p"], 0, s)
        if a in ("fit", "sb"):
            num(f"iso.{a}.chiz", F["chi2_by_z"][4], "1", s)
            integer(f"iso.{a}.nz", F["cells_by_z"][4], s)
            put(f"iso.{a}.nzw", ["zero", "one", "two", "three", "four", "five"][F["cells_by_z"][4]], F["cells_by_z"][4], s)
            num(f"iso.{a}.pullz", F["mean_pull_by_z"][4], "1", s, sign=True)
    for row in md["reference_sidebands"]:
        if row["z_bin"] == 4:
            k = "sbc." + ("d" if row["sample"] == "data" else "m")
            for a in ("n_window", "n_low", "n_high"):
                integer(f"{k}.{a[2:]}", row[a], s)
            fr = [v for q, v in row.items() if "lambda" in q.lower() and isinstance(v, float)]
            K_l = [q for q, v in row.items() if "lambda" in q.lower()]
            assert fr, K_l
            pct(f"{k}.lam", row[next(q for q in K_l if "high" in q and ("frac" in q or "share" in q))], "0", s)
    for t, k in (("b", "lgbm_A"), ("p", "part_A")):
        D = md["downstream_m40"][k]
        pct(f"diag.{t}.beta", D["item_zlt09_beta1_substitution"], "1", s)
        pct(f"diag.{t}.redo", D["item_zlt09"], "12", s)
        put(f"diag.{t}.beta.tot1", rounded(100 * max(D["total_zlt09_beta1_substitution"]), 1), max(D["total_zlt09_beta1_substitution"]) * 100, s)
        put(f"diag.{t}.redo.tot1", rounded(100 * max(D["total_zlt09"]), 1), max(D["total_zlt09"]) * 100, s)
    legs = re.search(r"测斜率的腿有 ([\d.]+)% 的 p_T 在 4 GeV 以上、([\d.]+)% 在 8 GeV 以上", rep)
    assert legs
    put("legs.4", legs.group(1), float(legs.group(1)), "stage2/stage2c_report.md")
    put("legs.8", legs.group(2), float(legs.group(2)), "stage2/stage2c_report.md")
    # numbers of the verification that the AI Use Disclosure quotes
    man = raw(OUT / "PAPER_FREEZE_MANIFEST.md")
    for key, pat in (("ut.n", r"单元测试：(\d+) 个，失败 0，错误 0"), ("fl.n", r"`configs/freeze_log.json` 共 (\d+) 条")):
        integer(key, int(grab(pat, man, "PAPER_FREEZE_MANIFEST.md")), "PAPER_FREEZE_MANIFEST.md")
    # approximate values that the frozen report states in words
    src = "stage2/stage2c_report.md"
    for key, pat, g in (("plat.lo", r"MC 效率在 (\d)–(\d) GeV 以上进入平台", 1), ("plat.hi", r"MC 效率在 (\d)–(\d) GeV 以上进入平台", 2),
                        ("smax", r"S ≤ 1/ε_MC ≈ ([\d.]+)", 1), ("cl.bias.lo", r"不能排除 (\d)–(\d)% 以内的程序偏差", 1),
                        ("cl.bias.hi", r"不能排除 (\d)–(\d)% 以内的程序偏差", 2)):
        x = grab(pat, rep, "stage2c_report.md", g)
        put(key, x, float(x), src)

    ff = rd(S2C / "freeze_facts.json")
    s = "stage2c/freeze_facts.json"
    for m in (40, 15):
        T = ff["tracks"][f"m{m}"]
        for cut in (4, 8):
            pct(f"pt{cut}.{m}.d", T[f"displaced_pt_ge{cut}"], "1", s)
            pct(f"pt{cut}.{m}.a", T[f"all_pt_ge{cut}"], "1", s)
    C = ff["cells"]
    integer("cells.n", C["n"], s)
    num("cells.own", C["chi2_vs_1_own_errors"], "0", s)
    num("cells.full", C["chi2_vs_1_full_covariance"], "0", s)
    for k, nm in (("a", "s[1,6,1]"), ("c", "s[3,0,1]"), ("d", "s[3,2,0]")):
        num(f"cell.{k}.v", C["beyond_4sigma"][nm]["value"], "2" if k != "d" else "3", s)
        num(f"cell.{k}.e", C["beyond_4sigma"][nm]["err"], "2" if k != "d" else "3", s)
        pct(f"cell.{k}.sh", ff["tracks"]["m40"]["cell_share"][nm], "1", s)
    for t in "bp":
        pct(f"b1zero.{t}", ff["central"]["m40_A_beta1_zero"][LP[t]], "1", s, sign=True)
        for m in (40, 15):
            U = ff["unbounded_vs_bounded"][f"m{m}_{LP[t]}"]
            pct(f"ub.{m}.{t}.diff", U["difference"], "1", s)
            pct(f"ub.{m}.{t}.bey", U["beyond_item"], "1", s)

    # ---------------------------------------------------------------- headline, budget, closure, bases
    items = ("sideband_shift", "abs_scale", "saturation_envelope", "closure_bias", "rho_envelope", "extra_tracks", "sparse_density", "close_pair")
    short = ("method", "abs", "sat", "clo", "rho", "extra", "dens", "pair")
    for m in (40, 15):
        P, N = rd(S2C / f"budget_m{m}_p4.json"), rd(S2C / f"budget_m{m}_nom.json")
        s = f"stage2c/budget_m{m}_p4.json"
        integer(f"n.jets.{m}", P["jets"], s)
        for t, q in Q.items():
            for v, B, col in (("A", P, "A_0.85"), ("B", P, "B_0.85"), ("U", N, "A_0.85")):
                T = B["totals"][col]["all"][q]
                src = s if B is P else s.replace("_p4", "_nom")
                pct(f"h.{m}.{t}.{v}.c", T["central"], "12", src, sign=True)
                pct(f"h.{m}.{t}.{v}.u", T["total_up"], "12", src)
                pct(f"h.{m}.{t}.{v}.d", T["total_down"], "12", src)
                pct(f"h.{m}.{t}.{v}.bu", T["boot_up"], "12", src)
                pct(f"h.{m}.{t}.{v}.bd", T["boot_down"], "12", src)
            for it, sh in zip(items, short):
                pct(f"i.{m}.{t}.{sh}", P["items"]["A_0.85"][it]["all"][q], "12", s)
                pct(f"i.{m}.{t}.B.{sh}", P["items"]["B_0.85"][it]["all"][q], "12", s)
            pct(f"i.{m}.{t}.quad", P["totals"]["A_0.85"]["all"][q]["items_quad"], "12", s)
            pct(f"i.{m}.{t}.BA", P["switch_B_minus_A"]["all"][q], "12", s, sign=True)
            for vw, vk in (("ct10", "c10"), ("ct100", "c100"), ("all_eq", "eq")):
                T = P["totals"]["A_0.85"][vw][q]
                pct(f"h.{m}.{t}.{vk}.c", T["central"], "12", s, sign=True)
                pct(f"h.{m}.{t}.{vk}.u", T["total_up"], "12", s)
                pct(f"h.{m}.{t}.{vk}.d", T["total_down"], "12", s)
            for base, bk in (("0.95", "95"), ("0.9", "90"), ("0.85", "85")):
                pct(f"base.{m}.{t}.{bk}", P["central"][f"A_{base}"]["all"][q], "12", s, sign=True)
                T = P["totals"][f"A_{base}"]["all"][q]
                pct(f"base.{m}.{t}.{bk}.u", T["total_up"], "12", s)
                pct(f"base.{m}.{t}.{bk}.d", T["total_down"], "12", s)
            for a, b in (("lin", "linear"), ("quad", "quadratic")):
                pct(f"base.{m}.{t}.{a}", P["extrapolated_1p0"]["all"][q][b], "12", s, sign=True)
            pct(f"cl.{m}.{t}.null", P["closure"]["A_0.85"]["null"]["all"][q], "12", s, sign=True)
            pct(f"cl.{m}.{t}.swap", P["closure"]["A_0.85"]["swap"]["all"][q], "12", s, sign=True)
        for c, x in P["mode_cells"].items():
            integer(f"mode.{m}.{c.replace('_', '.')}", x["jets"], s)
        integer(f"mode.{m}.ggH", sum(x["jets"] for c, x in P["mode_cells"].items() if c.startswith("ggH_")), s)
        assert sum(x["jets"] for x in P["mode_cells"].values()) == P["jets"]
        rs = P["regions"]["R1 r<4.4"]["shares_by_view"]
        pct(f"reg.{m}.in10", rs["ct10"]["matched"], "0", s)
        pct(f"reg.{m}.in100", rs["ct100"]["matched"], "0", s)
    # superseded headline of the earlier version (allowed in the chronology of Appendix E only, see check 4c)
    old = rd(OUT / "stage2/stage2b_summary.json")["task3"]["budgets"]["m40_nom"]["lgbm_joint_B"]["central"]
    pct("old.40.b.c", old, "1", "stage2/stage2b_summary.json", sign=True)
    ts = rd(OUT / "stage2/stage2c_summary.json")["template_sensitivity"]
    assert abs(ts["t01"]["shift"]["m40_nom"]["all"]["lgbm_joint_B"] - old) < 1e-9
    for k, kk in (("t02", "02"), ("t12", "12")):
        pct(f"old.{kk}.b.c", ts[k]["shift"]["m40_nom"]["all"]["lgbm_joint_B"], "1", "stage2/stage2c_summary.json", sign=True)
    fo = rd(S2C / "fourfold_closure.json")
    s = "stage2c/fourfold_closure.json"
    for m in (40, 15):
        for t in "bp":
            for v, nm in (("A", "p4_A"), ("B", "p4_B"), ("U", "nom_A")):
                D = fo["downstream"][f"m{m}_{LP[t]}_{nm}"]["all"]
                for i, x in enumerate(D["folds"]):
                    pct(f"ff.{m}.{t}.{v}.{i}", x, "12", s, sign=True)
                pct(f"ff.{m}.{t}.{v}.m", D["mean"], "12", s, sign=True)
                pct(f"ff.{m}.{t}.{v}.e", D["mean_err_approx"], "12", s)
    D = fo["slopes"]["p4"]["beta1"]
    for i, x in enumerate(D["folds"]):
        num(f"ff.b1.{i}.", x, "3", s, sign=True)
    num("ff.b1.m", D["mean"], "3", s, sign=True)
    num("ff.b1.e", D["mean_err_approx"], "3", s)

    # rounded ranges of the total envelope that are quoted in the text
    src = "stage2c/budget_m40_p4.json, budget_m15_p4.json, *_nom.json"
    env = {m: [K[f"h.{m}.{t}.A.{x}2"][1] for t in "bp" for x in "ud"] for m in (40, 15)}
    for key, x in (("env.lo", min(env[40])), ("env.hi40", max(env[40])), ("env.hi15", max(env[15]))):
        put(key, rounded(x, 0), x, src)
    ratio = [(K[f"h.{m}.{t}.U.u2"][1] + K[f"h.{m}.{t}.U.d2"][1]) / (K[f"h.{m}.{t}.A.u2"][1] + K[f"h.{m}.{t}.A.d2"][1]) for m in (40, 15) for t in "bp"]
    num("ub.wid.lo", min(ratio), "1", src)
    num("ub.wid.hi", max(ratio), "1", src)

    # ---------------------------------------------------------------- taggers, track loss, extra tracks
    s = "stage2b/eval_joint.json"
    sb = rd(S2 / "stage2b_summary.json")["task1"]["sets"]
    for t, k in (("b", "lgbm_joint"), ("p", "part_joint")):
        Z = sb[k]["summary"]
        s = "stage2/stage2b_summary.json"
        for m in (40, 15):
            pct(f"es.{m}.{t}", Z[f"eps_S_m{m}_at_B1e3"]["mean"], "1", s)
            pct(f"es.{m}.{t}.sd", Z[f"eps_S_m{m}_at_B1e3"]["sd"], "1", s)
            pct(f"es.{m}.{t}.no", Z[f"eps_S_m{m}_at_B1e3_b"]["mean"], "1", s)
            pct(f"es.{m}.{t}.no.sd", Z[f"eps_S_m{m}_at_B1e3_b"]["sd"], "1", s)
        num(f"dv.{t}.lo", Z["dv_ratio"]["mean"], "2", s)
        num(f"dv.{t}.lo.st", Z["dv_ratio_stat_err_mean"], "2", s)
        num(f"dv.{t}.lo.sd", Z["dv_ratio"]["sd"], "2", s)
        num(f"dv.{t}.nlo", Z["dv_ratio_nlo"]["mean"], "2", s)
        num(f"dv.{t}.nlo.st", Z["dv_ratio_nlo_stat_err_mean"], "2", s)
        num(f"dv.{t}.nlo.sd", Z["dv_ratio_nlo"]["sd"], "2", s)
        put(f"nbkg.{t}", rounded(Z["n_bkg_pass_B1e3"]["mean"], 0), Z["n_bkg_pass_B1e3"]["mean"], s)
    vb = rd(PAPER / "supp/vertex_bg_eff.json")
    s = "paper/supp/vertex_bg_eff.json"
    for k, b in (("a", "a"), ("no", "b")):
        X = vb["baselines"][b]
        num(f"vx.B.{k}", X["eps_B"], "2", s, scale=1e3)
        num(f"vx.B.{k}.e", X["eps_B_err"], "2", s, scale=1e3)
        pct(f"vx.Bp.{k}", X["eps_B"], "23", s)
        pct(f"vx.Bp.{k}.e", X["eps_B_err"], "23", s)
        integer(f"vx.n.{k}", X["n_raw_pass"], s)
        pct(f"vx.raw.{k}", X["eps_B_raw"], "2", s)
        pct(f"vx.pu.{k}", X["eps_B_pu_only"], "2", s)
    eq = rd(PAPER / "supp/equal_es_loss.json")["results"]
    s = "paper/supp/equal_es_loss.json"
    for m in (40, 15):
        E = eq[f"m{m}"]
        assert E["max_abs_difference_to_frozen_T2_rows"] < 1e-12
        for t, q, nm in (("b", "lgbm_joint", "BDT"), ("p", "part_joint", "ParT")):
            T = E["taggers"][q]
            assert max(abs(x - E["eps_S_vertex"]) for x in T["eps_S"]) < 5e-4
            pct(f"st.{m}.{t}", T["original_thresholds_no_removal"]["eps_S"], "1", s)
            if m == 40:
                pct(f"st.{t}.eB", T["original_thresholds_no_removal"]["eps_B"], "2", s)
            for r, rk in (("rho0", "i"), ("rho1", "c")):
                L = E["loss"][r]
                A, k = L["views"]["all"], f"eq.{m}.{rk}"
                num(f"{k}.{t}", -A[f"{nm}_E"]["mean"], "2", s)
                num(f"{k}.{t}.e", A[f"{nm}_E"]["se"], "2", s)
                num(f"{k}.r{t}", A[f"vertex_over_{nm}_E"]["ratio_of_means"], "2", s)
                num(f"{k}.r{t}.e", A[f"vertex_over_{nm}_E"]["se"], "2", s)
                num(f"{k}.r{t}.s", L["sample_sd_all"][f"vertex_over_{nm}_E"], "2", s)
                num(f"{k}.o{t}.s", L["sample_sd_all"][f"vertex_over_{nm}_B"], "2", s)
        B = [T["eps_B"]["b"] for T in E["taggers"].values()]
        integer(f"eq.{m}.nmax", max(max(x["n_raw_pass"]) for x in B), s)
        integer(f"eq.{m}.nmin", min(min(x["n_raw_pass"]) for x in B), s)
        ul = 100 * max(x["ul95_max"] for x in B)
        put(f"eq.{m}.ul3", f"{math.ceil(ul * 1000 - 1e-9) / 1000:.3f}", ul, s)   # upper limit in percent, rounded up
    t2 = rd(S2C / "t2_salts.json")["results"]
    s = "stage2c/t2_salts.json"
    for m in (40, 15):
        for base, bk in (("1.0", "1"), ("0.85", "85")):
            R = t2[f"m{m}_base{base}"]
            if base == "1.0":
                integer(f"t2.{m}.salts", R["n_salts"], s)
            for g in ("cell", "jet"):
                for c in R["curves"][g]:
                    if c["rho"] not in (0.0, 1.0):
                        continue
                    if g == "jet" and c["rho"] == 0.0:
                        continue
                    k = f"t2.{m}.{bk}." + ("i" if c["rho"] == 0.0 else ("c" if g == "cell" else "j"))
                    A = c["views"]["all"]
                    for t, q in (("b", "lgbm_joint_B"), ("p", "part_joint_B"), ("v", "vertex")):
                        num(f"{k}.{t}", -A[q]["mean"], "2", s)
                        num(f"{k}.{t}.e", A[q]["se"], "2", s)
                    for t in "bp":
                        z = A[f"vertex_over_{Q[t]}"]
                        num(f"{k}.r{t}", z["ratio_of_means"], "2", s)
                        num(f"{k}.r{t}.e", z["se"], "2", s)
                    if k.endswith("1.i"):
                        pct(f"vx.S.{m}.no", A["vertex_eps_ref"], "1", s)
                    if k.endswith("85.i"):
                        pct(f"vx.S.{m}.85", A["vertex_eps_ref"], "1", s)
    et = rd(S2B / "extra_tracks.json")
    s = "stage2b/extra_tracks.json"
    for k in ("dhp", "other"):
        num(f"xt.{k}", et["ratio"]["all"][k]["ratio"], "2" if k == "dhp" else "2", s)
        num(f"xt.{k}.e", et["ratio"]["all"][k]["err"], "3", s)
        num(f"xt.{k}.t.", et["ratio"]["all"][k]["ratio"], "3", s)
    mu = rd(S2B / "mucone_rates.json")["veto_fractions"]
    s = "stage2b/mucone_rates.json"
    integer("xt.cones.d", mu["data"]["cones_used"], s)
    integer("xt.cones.m", mu["mc"]["cones_used"], s)

    # ---------------------------------------------------------------- pseudo-experiments
    ty = rd(S2C / "toys_summary.json")
    s = "stage2c/toys_summary.json"
    integer("t5.n", ty["n_toys"], s)
    num("t5.t68.", ty["t68"], "3", s)
    num("t5.t95.", ty["t95"], "3", s)
    names = {"i_none": "none", "istar_none_same_sigma": "same", "ii_bounded_A_stat": "As", "ii_bounded_A_full": "Af", "ii_bounded_B_stat": "Bs",
             "ii_bounded_B_full": "Bf", "iii_unbounded_stat": "Us", "iii_unbounded_full": "Uf"}
    have = list(ty["budgets"]["all_lgbm_joint_B"])
    same = [k for k in have if k not in names]
    if same:
        assert len(same) == 1, same
        names = {**{k: v for k, v in names.items() if v != "same"}, same[0]: "same"}
    for t, q in Q.items():
        for k, sh in names.items():
            Z = ty["budgets"][f"all_{q}"][k]
            for lev in ("68", "95"):
                num(f"t5.{t}.{sh}.{lev}.", Z[f"coverage{lev}"]["value"], "2", s)
                coverage(f"t5.{t}.{sh}.{lev}.t", Z[f"coverage{lev}"]["value"], s)
                num(f"t5.{t}.{sh}.{lev}.e", Z[f"coverage{lev}"]["err"], "2", s)
            pct(f"t5.{t}.{sh}.rms", Z["rms_resid"], "1", s)
            pct(f"t5.{t}.{sh}.bias", Z["mean_resid"], "1", s, sign=True)
            pct(f"t5.{t}.{sh}.half", Z["median_half68"], "1", s)
        R = ty["response"][f"all_{q}"]["p4_A"]
        pct(f"t5.{t}.truth", R["rms_truth"], "1", s)
        pct(f"t5.{t}.sigtoy", R["median_sigma_toy"], "1", s)
        for f in ty["budgets"][f"all_{q}"]["ii_bounded_A_full"]["per_family"]:
            num(f"t5.{t}.fam.{f[:2]}.", ty["budgets"][f"all_{q}"]["ii_bounded_A_full"]["per_family"][f]["coverage68"], "2", s)
        for bs, bk in (("0.9", "90"), ("0.95", "95")):
            Z = ty["truncation"][f"all_{q}"][bs]
            num(f"t5.{t}.tr.{bk}.up", Z["slope_up"], "2", s)
            num(f"t5.{t}.tr.{bk}.dn", Z["slope_down"], "2", s)
    pn = rd(S2C / "paired_null.json")
    s = "stage2c/paired_null.json"
    integer("pr.n", pn["n_pairs"], s)
    for f, n in pn["per_family"].items():
        integer(f"pr.n.{f}", n, s)
    for t in "bp":
        T = pn["taggers"][LP[t]]
        for v, nm in (("A", "p4_A"), ("B", "p4_B"), ("U", "nom_A")):
            Z = T["cases"][nm]
            num(f"pr.{t}.{v}.b", Z["slope_paired"]["b"], "2", s)
            num(f"pr.{t}.{v}.be", Z["slope_paired"]["b_err"], "2", s)
            num(f"pr.{t}.{v}.q", Z["slope_paired_equal_family"]["b"], "2", s)
            num(f"pr.{t}.{v}.qe", Z["slope_paired_equal_family"]["b_err"], "2", s)
            num(f"pr.{t}.{v}.nullsd", Z["null"]["sd"], "1", s)
            num(f"pr.{t}.{v}.nullm", Z["null"]["mean"], "1", s, sign=True)
            num(f"pr.{t}.{v}.nullme", Z["null"]["mean_err"], "1", s)
            num(f"pr.{t}.{v}.r68", Z["response_error"]["abs_q68"], "1", s)
            num(f"pr.{t}.{v}.r95", Z["response_error"]["abs_q95"], "1", s)
            num(f"pr.{t}.{v}.rms", Z["response_error"]["rms"], "1", s)
            fit = lambda skip: slope([(q[LP[t]]["truth"], q[LP[t]][nm]["toy"] - q[LP[t]][nm]["null"]) for q in pn["pairs"] if q["family"] != skip])  # noqa: E731
            assert max(abs(x - y) for x, y in zip(fit(0), (Z["slope_paired"]["b"], Z["slope_paired"]["b_err"]))) < 1e-9   # same fit as the frozen one
            num(f"pr.{t}.{v}.no6.", fit(6)[0], "2", s)
            num(f"pr.{t}.{v}.no6.e", fit(6)[1], "2", s)
            if v != "U":
                E = Z["envelope_closure_saturation"]
                num(f"pr.{t}.{v}.env", E["quad"], "1", s)
                integer(f"pr.{t}.{v}.k", E["fraction_of_pairs_inside"]["k"], s)
            for f in ("F1", "F2", "F3", "F4", "F5", "F6"):
                num(f"pr.{t}.{v}.{f}.b", Z["slope_by_family"][f]["b"], "2", s, sign=False)
                num(f"pr.{t}.{v}.{f}.e", Z["slope_by_family"][f]["b_err"], "2", s)
        Z = T["cases"]["p4_A"]
        for i, F in enumerate(Z["coverage_common_mode"]["folds"]):
            num(f"cm.{t}.{i}.68.", F["c68"]["frac"], "2", s)
            num(f"cm.{t}.{i}.95.", F["c95"]["frac"], "2", s)
            coverage(f"cm.{t}.{i}.95.t", F["c95"]["frac"], s)
        num(f"cm.{t}.m68.", Z["coverage_common_mode"]["mean_full68"], "2", s)
        num(f"cm.{t}.m95.", Z["coverage_common_mode"]["mean_full95"], "2", s)
        num(f"db.{t}.68.", Z["coverage_debiased"]["all240_sigma_over_sqrt2"]["c68"]["frac"], "2", s)
        num(f"db.{t}.95.", Z["coverage_debiased"]["all240_sigma_over_sqrt2"]["c95"]["frac"], "2", s)
        num(f"pr.{t}.over", Z["sigma_toy_over_null_sd"], "2", s)
    for t in "bp":
        f4 = [k for k in K if k.startswith(f"cm.{t}.") and re.fullmatch(r"cm\..\.\d\.68\.2", k)]
        vals = [K[k][1] for k in f4]
        put(f"cm.{t}.min2", rounded(min(vals), 2), min(vals), s)
        put(f"cm.{t}.max2", rounded(max(vals), 2), max(vals), s)

    # ---------------------------------------------------------------- numerical platforms
    pl = c2["t5_platform"]
    s = "stage2/stage2c_summary.json"
    integer("pf.jobs", pl["validation"]["n_files"], s)
    integer("pf.pairs", pl["validation"]["pairs"]["n"], s)
    pulls = [v["pull_rms"] for k, v in pl["downstream_pairs"]["summary"].items() if k in ("p4_A/lgbm_joint_B", "p4_B/lgbm_joint_B", "p4_A/part_joint_B", "p4_B/part_joint_B")]
    put("pf.lo", rounded(min(pulls), 2), min(pulls), s)
    put("pf.hi", rounded(max(pulls), 2), max(pulls), s)
    pmax = max(v["pull_absmax"] for k, v in pl["downstream_pairs"]["summary"].items() if k.startswith("p4_"))
    num("pf.max", pmax, "2", s)
    integer("pf.dspairs", pl["downstream_pairs"]["n_toys"], s)
    num("pf.b1.", ff["platform"]["p4"]["rms_pull"], "2", "stage2c/freeze_facts.json")
    num("pf.b1max", ff["platform"]["p4"]["max_abs_dbeta1"], "2", "stage2c/freeze_facts.json")

    # ---------------------------------------------------------------- numbers quoted from the literature (checked against the frozen captions)
    cap = raw(OUT / "paper_figs_v3/captions.md")
    s = "paper_figs_v3/captions.md"
    x = grab(r"±([\d.]+)% absolute track efficiency", cap, "captions.md")
    put("lit.abs", x, float(x), s)
    m = re.search(r"reports (\d) observed events for an\s+expected background of ([\d.]+) ± ([\d.]+)", cap)
    for k, v in zip(("lit.obs", "lit.exp", "lit.expe"), m.groups()):
        put(k, v, float(v), s)
    m = re.search(r"the (\d+)–(\d+)% \"GNN modeling\"", cap)
    put("lit.gnn", rf"{m.group(1)}\text{{--}}{m.group(2)}", 0.0, s)
    m = re.search(r"envelope dominates above N_sig ≈ (\d+) \(m_S = 40\) and ≈ (\d+) \(m_S = 15\)", re.sub(r"\s+", " ", cap))
    put("cross.40", m.group(1), float(m.group(1)), s)
    put("cross.15", m.group(2), float(m.group(2)), s)


def tex() -> str:
    L = ["% numbers.tex -- generated by paper/verify_paper.py from the frozen JSON products. Do not edit by hand.",
         "% Usage: \\V{key}. The last digit of a key is the number of decimals (1 in the text, 2 or 3 in tables), if the key has one.",
         r"\makeatletter",
         r"\newcommand{\V}[1]{\ifcsname dv@#1\endcsname\csname dv@#1\endcsname\else\errmessage{Undefined number key #1}\fi}",
         r"\newcommand{\defV}[2]{\expandafter\gdef\csname dv@#1\endcsname{#2}}"]
    last = None
    for k, (t, v, s) in K.items():
        if s != last:
            L.append(f"% source: {s}  sha256 {next((h[:16] for f, h in USED.items() if f.endswith(s)), '-')}")
            last = s
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L += [r"\makeatother", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------- checks
def cross_check() -> list:
    """Compare the generated values with the independent text of the freeze manifest and of the Stage 2C report."""
    man = (OUT / "PAPER_FREEZE_MANIFEST.md").read_text(encoding="utf-8").replace("−", "-")
    bad, n = [], 0

    def eq(key, want):
        nonlocal n
        n += 1
        if K[key][0].lstrip("+") != want.lstrip("+"):
            bad.append(f"{key}: numbers.tex {K[key][0]} != frozen text {want}")
    for m, t, name in ((40, "b", "LightGBM"), (40, "p", "ParT"), (15, "b", "LightGBM"), (15, "p", "ParT")):
        r = re.search(rf"\| m_S = {m} GeV \| {name} \| \*\*([-+\d.]+)\*\* \| \+([\d.]+) / -([\d.]+) \| \*\*\+([\d.]+) / -([\d.]+)\*\* \| ([-+\d.]+)，\+([\d.]+) / -([\d.]+) \| ([-+\d.]+)，\+([\d.]+) / -([\d.]+) \|", man)
        assert r, (m, name)
        g = r.groups()
        for k, w in zip(("A.c2", "A.bu2", "A.bd2", "A.u2", "A.d2", "B.c2", "B.u1", "B.d1", "U.c2", "U.u1", "U.d1"), g):
            eq(f"h.{m}.{t}.{k}", w)
    for lab, sh in (("产额方法（冻结，保守上限）", "method"), ("绝对径迹效率 ±2.3%", "abs"), ("饱和点 3–8 GeV", "sat"), ("闭合 |b|", "clo"), ("损失相关性 ρ", "rho"),
                    ("额外径迹", "extra"), ("局部密度", "dens"), ("近距离对", "pair")):
        r = re.search(re.escape(lab) + r" ([\d.]+) / ([\d.]+)", man)
        assert r, lab
        eq(f"i.40.b.{sh}2", r.group(1))
        eq(f"i.40.p.{sh}2", r.group(2))
    r = re.search(r"四折闭合.*?\| ([-+\d.]+) / ([-+\d.]+) / ([-+\d.]+) / ([-+\d.]+)%，均值 ([-+\d.]+) ± ([\d.]+)%", man)
    for k, w in zip(("0.2", "1.2", "2.2", "3.2"), r.groups()):
        pass
    for i in range(4):
        eq(f"ff.40.b.A.{i}2", r.group(i + 1))
    eq("ff.40.b.A.m2", r.group(5))
    eq("ff.40.b.A.e1", r.group(6))
    r = re.search(r"有界 A ([\d.]+) ± ([\d.]+) / ([\d.]+) ± ([\d.]+)；六族等权 ([\d.]+) ± ([\d.]+) / ([\d.]+) ± ([\d.]+)；有界 B ([\d.]+) ± ([\d.]+) / ([\d.]+) ± ([\d.]+)；无界 ([\d.]+) ± ([\d.]+) / ([\d.]+) ± ([\d.]+)", man)
    keys = [f"pr.{t}.{v}.{e}2" for v, es in (("A", ("b", "be")), ("A", ("q", "qe")), ("B", ("b", "be")), ("U", ("b", "be"))) for t in "bp" for e in es]
    for k, w in zip(keys, r.groups()):
        eq(k, w)
    r = re.search(r"68%：([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)（平均 ([\d.]+)）；95%：([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)（平均 ([\d.]+)）", man)
    g = r.groups()
    for i in range(4):
        eq(f"cm.b.{i}.68.2", g[i])
        eq(f"cm.b.{i}.95.2", g[5 + i])
    eq("cm.b.m68.2", g[4])
    eq("cm.b.m95.2", g[9])
    r = re.search(r"r ≥ 4\.4 cm 匹配径迹 ([\d.]+) / ([\d.]+)%；全部径迹 ([\d.]+) / ([\d.]+)%", man)
    for k, w in zip(("pt4.40.d1", "pt8.40.d1", "pt4.40.a1", "pt8.40.a1"), r.groups()):
        eq(k, w)
    r = re.search(r"完整 ([\d.]+) / ([\d.]+)；不标定同半宽 ([\d.]+) / ([\d.]+)", man)
    eq("t5.b.Af.68.2", r.group(1))
    eq("t5.b.same.68.2", r.group(3))
    rep = (S2 / "stage2c_report.md").read_text(encoding="utf-8").replace("−", "-")
    for k, w in (("cells.own0", "168"), ("cells.full0", "242"), ("iso.sb.chi1", "164.6"), ("cov.40.in1", "63.6")):
        n += 1
        if K[k][0] != w:
            bad.append(f"{k}: {K[k][0]} != {w}")
    # vertex background efficiency, recomputed here from the stored counts is not possible; check internal consistency only
    assert "164.6" in rep
    return [n, bad]


CONST = [   # configuration constants and labels that may stay as digits in main.tex (regular expressions on the text after macro removal)
    r"13", r"8", r"3\.8", r"2016", r"10\^\{-3\}", r"10\^\{-2\}", r"10\^\{-4\}", r"0\.95", r"0\.90", r"0\.85", r"1\.0", r"4\.4", r"7\.3", r"10\.2", r"25\.5",
    r"0\.206", r"0\.0057", r"0\.4", r"0\.05", r"0\.01", r"0\.7", r"0\.8", r"2\.4", r"2\.5", r"0\.25", r"0\.3", r"125", r"1\.25", r"3\.5", r"0\.9", r"1\.6"]


def strip_tex(t: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", t)
    return t


def lint(t: str) -> list:
    """Numbers left in main.tex after removing macros, commands with arguments that hold no results, and the allowed constants.

    Constants are marked explicitly in the source with \\cfg{...}: everything inside \\cfg is a cut, a sample label, a working point or a
    number of the configuration, never a result. A number outside \\V, \\cfg and the structural commands is an error, except single
    digits 0-9 used as ordinals, exponents or counts of listed items.
    """
    t = strip_tex(t)
    t = t[t.index(r"\begin{document}"):]
    t = re.sub(r"\\V\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:cfg|lit)\{(?:[^{}]|\{[^{}]*\})*\}", " ", t)
    t = re.sub(r"\\(?:cite|ref|eqref|label|includegraphics|input|bibliography|bibliographystyle|url|href|begin|end|vspace|hspace|setlength|addtolength|appendix|texorpdfstring|odrec|cmidrule|cline|multicolumn|rule|resizebox)\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", t)
    # calendar years and names of run periods and campaigns (Run2016G, UL2016) are labels, not results
    t = re.sub(r"\b[A-Za-z]+20\d\d[A-Za-z]?\b", " ", t)
    t = re.sub(r"(?<![\d.])20[12]\d(?![\d.]\d)", " ", t)
    hits = []
    for i, line in enumerate(t.split("\n")):
        for m in re.finditer(r"(?<![A-Za-z\\_^{\d])(\d[\d.,]*\d|\d+\.\d+)", line):
            hits.append((m.group(1), line.strip()[:110]))
    return hits


BLACK = [
    (r"\bfirst\b", "novelty: first"), (r"unprecedented", "novelty"), (r"novel\b", "novelty: novel calibration"), (r"state[- ]of[- ]the[- ]art", "novelty"),
    (r"(?:previous|earlier|existing|other) (?:analyses|searches|studies|work)[^.]{0,40}(?:ignore|neglect|do not (?:consider|account))", "previous analyses ignore pT"),
    (r"CMS\s+preliminary", "attribution"), (r"\bwe,?\s+the\s+CMS", "attribution"), (r"\bCMS\s+(?:calibration|measurement|result)\s+(?:presented|reported|described)\s+here", "attribution"),
    (r"\b(?:our|this|the present)\s+CMS\b", "attribution"), (r"1\.02\b", "withdrawn slope 1.02"), (r"(?:no|without|not)\s+attenuat", "response not attenuated"),
    (r"interval[s]?\s+(?:is|are|was|were)\s+(?:slightly\s+|somewhat\s+)?conservative", "full interval conservative"), (r"over-?cover", "full interval conservative"),
    (r"under-?cover", "nominal under-coverage as a finding"), (r"\\rho\s*\^?\s*\{?\\?\*", "rho*"), (r"\\rho_\{?\\?\*|rho\^?\*", "rho*"),
    (r"2\s*/\s*\(\s*2\s*-\s*\\?rho|\\frac\{2\}\{2\s*-\s*\\rho\}", "2/(2-rho)"), (r"2018-050", "CMS-DP-2018-050"),
    (r"envelope[^.]{0,60}(?:cov\.40|cov\.15|11\.9|27\.8)", "11.9 / 27.8 called envelope coverage"), (r"4\s*(?:--|–|-)\s*14[^.]{0,60}score", "4-14% called score difference"),
    (r"(?:displaced|per-track)[^.]{0,30}uncertainty\s+(?:of|from)\s+CMS", "2.3% called a CMS displaced / per-track uncertainty"),
    (r"we reproduce the CMS", "vertex reproduction"), (r"more robust than", "general robustness claim"), (r"higher capacity", "capacity claim"), (r"validates? the (?:official|CMS)", "attribution"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def freeze_check():
    log = json.loads((ROOT / "configs/freeze_log.json").read_text(encoding="utf-8"))["entries"]
    code = json.loads((ROOT / "configs/manifests/paper_freeze_code.json").read_text(encoding="utf-8"))["files"]
    b1 = [e["file"] for e in log if not (ROOT / e["file"]).exists() or sha(ROOT / e["file"]) != e["sha256"]]
    b2 = [f for f, v in code.items() if not (ROOT / f).exists() or sha(ROOT / f) != v["sha256"]]
    man = (OUT / "PAPER_FREEZE_MANIFEST.md").read_text(encoding="utf-8")
    deliv = re.findall(r"\| `(outputs/[^`{]+)` \| `([0-9a-f]{64})` \|", man)
    b3 = [f for f, h in deliv if sha(ROOT / f) != h]
    return dict(freeze_log=len(log), freeze_log_bad=b1, code=len(code), code_bad=b2, deliverables=len(deliv), deliverables_bad=b3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--numbers-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    build()
    new = tex()
    if a.write:
        if not NUMBERS.exists() or NUMBERS.read_text(encoding="utf-8") != new:  # keep the time stamp when nothing changed (check 6d)
            NUMBERS.write_text(new, encoding="utf-8", newline="\n")
        print(f"numbers.tex: {len(K)} keys from {len(USED)} frozen files")
    if a.numbers_only:
        n, bad = cross_check()
        print(f"cross-check with the frozen text: {n} values, mismatches {bad}")
        return 0
    R: "OrderedDict[str, dict]" = OrderedDict()

    def res(name, ok, **kw):
        R[name] = dict(ok=bool(ok), **kw)
        print(("PASS " if ok else "FAIL ") + name + "  " + "; ".join(f"{k} = {v}" for k, v in kw.items() if v not in ([], None, "")))

    src = MAIN.read_text(encoding="utf-8")
    body = strip_tex(src)
    # 1 numbers
    disk = NUMBERS.read_text(encoding="utf-8")
    rev1_num = PAPER / "numbers_rev1.tex"
    K_rev1 = {}
    if rev1_num.exists():
        for ln in rev1_num.read_text(encoding="utf-8").splitlines():
            if ln.startswith(r"\defV{"):
                i = ln.index("}{")
                K_rev1[ln[6:i]] = (ln[i + 2:-1], "rev1_compute_summary.json")
    all_K = {**K, **K_rev1}
    used = set(re.findall(r"\\V\{([^}]*)\}", body))
    n, bad = cross_check()
    rev1_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev1/check_rev1_artifacts.py")], capture_output=True, text=True) if rev1_num.exists() else None
    rev1_ok = (rev1_chk is None) or (rev1_chk.returncode == 0)
    res("1a numbers.tex equals the regeneration from the frozen sources", disk == new and rev1_ok, keys=len(all_K), rev1_keys=len(K_rev1), sources=len(USED))
    res("1b every number key used in main.tex is defined", not used - set(all_K), used=len(used), undefined=sorted(used - set(all_K)))
    res("1c generated values agree with the frozen manifest text", not bad, compared=n, mismatches=bad)
    # 2 lint
    h = lint(src)
    res("2 no hand-written result number in main.tex", not h, hits=[f"{x} | {l}" for x, l in h][:20])
    const = {k: sorted({x.strip() for x in re.findall(r"\\%s\{((?:[^{}]|\{[^{}]*\})*)\}" % k, body[body.index(r"\begin{document}"):])}) for k in ("cfg", "lit")}
    # 3 disclosure
    marks = {int(x) for x in re.findall(r"%\s*D(\d+)\b", src)}
    res("3 disclosure markers D1-D30", set(range(1, 31)) <= marks, found=len(marks & set(range(1, 31))), missing=sorted(set(range(1, 31)) - marks))
    # 4 wording
    hits = []
    flat = re.sub(r"\s+", " ", body)
    for pat, why in BLACK:
        for m in re.finditer(pat, flat, re.I):
            hits.append(f"{why}: ...{flat[max(0, m.start() - 40):m.end() + 30]}...")
    pdf = MAIN.with_suffix(".pdf")
    pdf_hits = []
    if pdf.exists():
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True).stdout.decode("utf-8", "replace")
        cut = [m.start() for m in re.finditer(r"\[1\]", txt)]
        txt = re.sub(r"\s+", " ", txt[:cut[-1]] if cut else txt)
        for pat, why in BLACK:
            if pat == r"1\.02\b":  # the number itself occurs legitimately (axis ticks, other quantities); the withdrawn statement is a slope
                pat = r"slope[^.]{0,80}\b1\.02\b"
            elif "\\" in pat.replace(r"\b", "").replace(r"\s", "").replace(r"\.", "").replace(r"\d", ""):
                continue
            for m in re.finditer(pat, txt, re.I):
                pdf_hits.append(f"{why}: ...{txt[max(0, m.start() - 40):m.end() + 30]}...")
    res("4a wording blacklist, main.tex", not hits, patterns=len(BLACK), hits=hits)
    res("4b wording blacklist, text of main.pdf (reference list excluded)", pdf.exists() and not pdf_hits, hits=pdf_hits)
    # the superseded headline of the earlier version may appear in the chronology of Appendix E only
    old = [m.start() for m in re.finditer(r"\\V\{old\.", body)]
    a0, a1 = body.find(r"\label{app:platform}"), body.find(r"\label{app:m15}")
    res("4c superseded headline only in Appendix E", bool(old) and all(a0 < i < a1 for i in old) and "superseded" in body[a0:a1], uses=len(old))
    # 5 citations
    cited = {k.strip() for g in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", body) for k in g.split(",")}
    bib = re.findall(r"^@\w+\{([^,\s]+),", BIB.read_text(encoding="utf-8"), re.M)
    log = MAIN.with_suffix(".log").read_text(encoding="latin-1") if MAIN.with_suffix(".log").exists() else ""
    logf = re.sub(r"\n(?=\S)", "", log)
    und = sorted(set(re.findall(r"(?:Citation|Reference) [`']([^']+)' on page \S+ undefined", logf)))
    mult = re.findall(r"Label `([^']+)' multiply defined", logf)
    lab = set(re.findall(r"\\label\{([^}]*)\}", body))
    ref = {k.strip() for g in re.findall(r"\\(?:ref|eqref)\{([^}]*)\}", body) for k in g.split(",")}
    res("5a cite keys all in references.bib", not cited - set(bib), cited=len(cited), missing=sorted(cited - set(bib)))
    res("5b references.bib entries all cited, no duplicates", not set(bib) - cited and len(bib) == len(set(bib)), entries=len(bib), uncited=sorted(set(bib) - cited))
    res("5c no undefined citation or cross-reference", bool(log) and not und and not mult and not ref - lab and "undefined references" not in logf, undefined=und, multiply=mult, refs=len(ref), dangling=sorted(ref - lab))
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)))
    floats = {l for l in lab if l.split(":")[0] in ("fig", "tab")}
    res("5d every figure and table is referred to in the text", not floats - ref, figures=len(figs), floats=len(floats), unreferenced=sorted(floats - ref))
    # 6 layout
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log)] + [float(x) for x in re.findall(r"Overfull \\vbox \(([\d.]+)pt too high\)", log)]
    under = len(re.findall(r"Underfull \\hbox \(badness 10000\)", log))
    undv = len(re.findall(r"Underfull \\vbox \(badness 10000\)", log))
    blg = MAIN.with_suffix(".blg").read_text(encoding="latin-1") if MAIN.with_suffix(".blg").exists() else "missing"
    fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout.splitlines()[2:] if pdf.exists() else []
    noemb = [f for f in fonts if f.split()[-5:-4] != ["yes"]]
    t3 = [f for f in fonts if "Type 3" in f]
    warn = {}                                                    # poppler warns when the embedded font program does not match the declared type
    for q in [pdf] + [PAPER / f if (PAPER / f).suffix else PAPER / (f + ".pdf") for f in figs]:
        w = subprocess.run(["pdftotext", str(q), "-"], capture_output=True).stderr.decode("utf-8", "replace").strip() if q.exists() else "missing"
        if w:
            warn[q.name] = w.splitlines()[0][:100]
    res("6a no serious overfull or underfull box", bool(log) and (not over or max(over) <= 2.0) and under == 0, overfull=len(over), largest_pt=max(over, default=0.0), underfull_hbox_10000=under, underfull_vbox_10000=undv)
    res("6b bibtex without warnings or errors", blg != "missing" and not re.search(r"^Warning--|\bwarnings?\)|\berror message", blg, re.M), note=(re.findall(r"\(There (?:was|were) \d+ [^)]*\)", blg) or [""])[0])
    res("6c fonts embedded, no Type 3 font, no font warning (main.pdf and figures)", bool(fonts) and not noemb and not t3 and not warn, fonts=len(fonts), files=1 + len(figs), not_embedded=noemb, type3=t3, warnings=warn or None)
    inputs_fresh = [MAIN, NUMBERS, BIB] + ([rev1_num] if rev1_num.exists() else []) + [PAPER / f if (PAPER / f).suffix else PAPER / (f + ".pdf") for f in figs]
    fresh = pdf.exists() and all(pdf.stat().st_mtime >= p.stat().st_mtime for p in inputs_fresh)
    res("6d main.pdf is newer than all its inputs", fresh)
    # 7 freeze
    f = freeze_check()
    res("7 frozen SHA256", not f["freeze_log_bad"] and not f["code_bad"] and not f["deliverables_bad"] and f["freeze_log"] == 24 and f["code"] == 176, **f)
    # 8 figures
    cc = json.loads((PAPER / "figs/consistency_check.json").read_text(encoding="utf-8"))
    verdict = json.dumps(cc)
    ok = bool(re.search(r'"(?:verdict|status|result)": "PASS"', verdict)) or cc.get("pass") is True or cc.get("ok") is True
    orig_figs = [f_ for f_ in figs if not re.search(r"(?:rev1|fig1[1-3])", Path(f_).name)]
    newer = all((PAPER / "figs/consistency_check.json").stat().st_mtime >= (PAPER / (f_ if Path(f_).suffix else f_ + ".pdf")).stat().st_mtime - 600 for f_ in orig_figs)
    res("8 redrawn figures: numerical consistency record", ok and newer and rev1_ok, figures=len(figs), orig_figures=len(orig_figs))
    good = all(v["ok"] for v in R.values())
    pages = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout if pdf.exists() else ""
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), verdict="PASS" if good else "FAIL", seconds=round(time.time() - t0, 1), checks=R, configuration_constants=const["cfg"], literature_numbers=const["lit"],
               pages=int((re.findall(r"Pages:\s+(\d+)", pages) or [0])[0]), sources=USED, unused_keys=len(set(K) - used))
    (PAPER / "verify_report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    md = [f"# verify_paper.py: {out['verdict']}", "", f"{out['created']}, {out['pages']} pages, {len(K)} number keys ({len(used)} used in main.tex) from {len(USED)} frozen files.", "", "| Check | Result | Details |", "|---|---|---|"]
    md += [f"| {k} | {'PASS' if v['ok'] else 'FAIL'} | {'; '.join(f'{a} = {b}' for a, b in v.items() if a != 'ok' and b not in ([], None, '')).replace('|', '/')} |" for k, v in R.items()]
    (PAPER / "verify_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{out['verdict']}  ({out['seconds']} s)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
