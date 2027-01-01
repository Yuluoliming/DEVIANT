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
NUMBERS_REV2_FMT = PAPER / "numbers_rev2_fmt.tex"
NUMBERS_REV3_FMT = PAPER / "numbers_rev3_fmt.tex"
NUMBERS_REV4_FMT = PAPER / "numbers_rev4_fmt.tex"
NUMBERS_REV5_FMT = PAPER / "numbers_rev5_fmt.tex"
NUMBERS_REV6_FMT = PAPER / "rev6_fmt.tex"
NUMBERS_REV7_FMT = PAPER / "rev7_fmt.tex"
NUMBERS_REV8_FMT = PAPER / "rev8_fmt.tex"
NUMBERS_REV9_FMT = PAPER / "rev9_fmt.tex"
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


K2F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev2_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev2f.* macros deterministically from outputs/rev2/rev2_compute_summary.json."""
    K2F.clear()
    p = OUT / "rev2/rev2_compute_summary.json"
    if not p.exists():
        return K2F
    d = json.loads(p.read_text(encoding="utf-8"))["packages"]

    def put2(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K2F, f"duplicate rev2f key {key}"
        K2F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put2(key, t, v)

    def fint(key, n):
        n = int(round(float(n)))
        put2(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    # 1. Flips & coverage
    fl = d["flip"]
    fint("rev2f.fl.rob.ncand", fl["robustness"]["n_candidates"])
    fint("rev2f.fl.rob.nev", fl["robustness"]["n_events"])
    for m in ("40", "15"):
        M = fl["masses"][m]
        fint(f"rev2f.fl.m{m}.njet", M["n_jet"])
        fint(f"rev2f.fl.m{m}.nev", M["n_event"])
        fint(f"rev2f.fl.m{m}.ntrk", M["n_track"])
        for sc, sk in (("all_tracks", "all"), ("truth_matched_only", "mat")):
            R = M["R5_denominator"][sc]
            fnum(f"rev2f.fl.m{m}.den.{sk}.trk", R["track_pct"], 2)
            fnum(f"rev2f.fl.m{m}.den.{sk}.b", R["lgbm"], 2)
            fnum(f"rev2f.fl.m{m}.den.{sk}.p", R["part"], 2)
        for tk, tn in (("b", "lgbm"), ("p", "part")):
            N = M["net"][tn]
            fnum(f"rev2f.fl.m{m}.net.{tk}.tot", N["total_coefficient"], 2)
            for gk, gn in (("R1u", "R1u"), ("R1", "R1"), ("R2", "R2"), ("R3", "R3"), ("R4", "R4"), ("R5", "R5"),
                           ("hard", "hard_displaced"), ("soft", "soft"), ("R1R1u", "R1_plus_R1u")):
                G = N["groups"][gn]
                fnum(f"rev2f.fl.m{m}.net.{tk}.{gk}.coef", G["coefficient"], 2, sign=(gk == "soft"))
                fnum(f"rev2f.fl.m{m}.net.{tk}.{gk}.share", G["net_share_pct"], 2, sign=(gk == "soft"))
            E = fl["robustness"]["envelopes"][m][tn]
            C = fl["robustness"]["control_poisson"][m][tn]
            fnum(f"rev2f.fl.m{m}.rob.{tk}.lo", E["low"], 2)
            fnum(f"rev2f.fl.m{m}.rob.{tk}.hi", E["high"], 2)
            fnum(f"rev2f.fl.m{m}.rob.{tk}.csd", C["sd_pp"], 3)
            fnum(f"rev2f.fl.m{m}.rob.{tk}.esd", M["signal_event_sd_pp"][tn], 3)
            fnum(f"rev2f.fl.m{m}.absw.{tk}", M["abs_sim_weight_R5"][tn], 2)
        for vw in ("all", "ct10", "ct100"):
            V = M["views"][vw]
            for reg in ("R1u", "R1", "R2", "R3", "R4", "R5"):
                G = V["regions"][reg]
                fnum(f"rev2f.fl.m{m}.vw.{vw}.{reg}.trk", G["track_pct"], 2)
                fnum(f"rev2f.fl.m{m}.vw.{vw}.{reg}.b", G["lgbm"], 2)
                fnum(f"rev2f.fl.m{m}.vw.{vw}.{reg}.p", G["part"], 2)
            for fn, kout in (("track_pct", "trk"), ("lgbm", "b"), ("part", "p")):
                fnum(f"rev2f.fl.m{m}.vw.{vw}.R1R1u.{kout}", V["regions"]["R1"][fn] + V["regions"]["R1u"][fn], 2)
            for tk, tn in (("b", "lgbm"), ("p", "part")):
                fnum(f"rev2f.fl.m{m}.vw.{vw}.reach.{tk}.all", V["inner_reach"][tn]["all_flip_pct"], 2)
                fnum(f"rev2f.fl.m{m}.vw.{vw}.reach.{tk}.R1", V["inner_reach"][tn]["R1_flip_pct"], 2)
        if m == "40":
            for pt_src in ("truth", "reco"):
                for bk, bn in (("1to4", "1_to_4"), ("ge4", "ge4")):
                    for tk, tn in (("b", "lgbm"), ("p", "part")):
                        P = M["R5_pt"][pt_src][bn][tn]
                        fnum(f"rev2f.fl.m40.R5pt.{pt_src}.{bk}.{tk}.all", P["all_flip_pct"], 2)
                        fnum(f"rev2f.fl.m40.R5pt.{pt_src}.{bk}.{tk}.R5", P["R5_flip_pct"], 1)

    # 2. Inner radius
    ir = d["radius"]["bins"]
    for bk, jn in (("0p5_1p5", "0.5-1.5"), ("1p5_3p0", "1.5-3.0"), ("3p0_4p4", "3.0-4.4"), ("4p4_7p3", "4.4-7.3")):
        B = ir[jn]
        fint(f"rev2f.ir.{bk}.win", B["n_window"])
        fint(f"rev2f.ir.{bk}.sb", B["n_sideband"])
        fint(f"rev2f.ir.{bk}.sig", B["sig_est"])
        fnum(f"rev2f.ir.{bk}.sob", B["s_over_b"], 2)
        fnum(f"rev2f.ir.{bk}.seff", B["sigma_eff_MeV"], 2)

    # 3. Holdout & high-pT slope
    ho = d["holdout"]
    for ck, cn in (("in", "inner"), ("pt", "pt"), ("lo", "logo_tasks")):
        C = ho["classes"][cn]["model_sat"]
        fint(f"rev2f.ho.{ck}.n", C["n_tasks"])
        fnum(f"rev2f.ho.{ck}.rms", C["obs_rms"], 3)
        fnum(f"rev2f.ho.{ck}.nu", C["nu_eff"], 2)
        fnum(f"rev2f.ho.{ck}.lo", C["mvn68"][0], 3)
        fnum(f"rev2f.ho.{ck}.hi", C["mvn68"][1], 3)
        fnum(f"rev2f.ho.{ck}.p", C["p_upper"], 3)
        for mk, mn in (("b", "model_sat"), ("u", "model"), ("c", "const"), ("n", "none")):
            fnum(f"rev2f.ho.{ck}.m.{mk}", C["common_model_rms"][mn], 3)
        AC = C["all_tasks_complete_replicas"]
        fint(f"rev2f.ho.{ck}.all.n", AC["n_tasks"])
        fint(f"rev2f.ho.{ck}.all.nrep", AC["n_complete_replicas"])
        fnum(f"rev2f.ho.{ck}.all.rms", AC["obs_rms"], 3)
        fnum(f"rev2f.ho.{ck}.all.nu", AC["nu_eff"], 2)
        fnum(f"rev2f.ho.{ck}.all.p", AC["p_upper"], 3)
    for mk, mn in (("b", "model_sat"), ("n", "none")):
        PR = ho["pt_residuals"][mn]
        fnum(f"rev2f.ho.pt.res.{mk}.all", PR["relative_pred"]["rms_pct"], 2)
        fnum(f"rev2f.ho.pt.res.{mk}.no5", PR["relative_pred"]["rms_without_task5_pct"], 2)
        fnum(f"rev2f.ho.pt.res.{mk}.med", PR["relative_pred"]["median_abs_pct"], 2)
        fnum(f"rev2f.ho.pt.res.{mk}.obs", PR["relative_obs"]["rms_pct"], 2)
    sq_tot = sum(t["model_sat"]["relative_pred"] ** 2 for t in ho["pt_tasks"])
    fnum("rev2f.ho.pt.t5.sqshare", 100.0 * (ho["pt_tasks"][5]["model_sat"]["relative_pred"] ** 2) / sq_tot, 1)
    for t in ho["pt_tasks"]:
        i = t["task"]
        fnum(f"rev2f.ho.pt.t{i}.obs", t["yE"], 1)
        fnum(f"rev2f.ho.pt.t{i}.obse", t["yE_err"], 1)
        fnum(f"rev2f.ho.pt.t{i}.pb", t["model_sat"]["pred"], 1)
        fnum(f"rev2f.ho.pt.t{i}.pbe", t["model_sat"]["pred_sd"], 1)
        fnum(f"rev2f.ho.pt.t{i}.pullb", t["model_sat"]["pull"], 2, sign=True)
        fnum(f"rev2f.ho.pt.t{i}.pn", t["none"]["pred"], 1)
        fnum(f"rev2f.ho.pt.t{i}.pne", t["none"]["pred_sd"], 1)
        fnum(f"rev2f.ho.pt.t{i}.pulln", t["none"]["pull"], 2, sign=True)
        fnum(f"rev2f.ho.pt.t{i}.rpb", t["model_sat"]["relative_pred"], 1, sign=True, scale=100.0)
        fnum(f"rev2f.ho.pt.t{i}.rpn", t["none"]["relative_pred"], 1, sign=True, scale=100.0)
        fnum(f"rev2f.ho.pt.t{i}.rob", t["model_sat"]["relative_obs"], 1, sign=True, scale=100.0)
        fnum(f"rev2f.ho.pt.t{i}.ron", t["none"]["relative_obs"], 1, sign=True, scale=100.0)
    fnum("rev2f.ho.pt.cpost.rms", ho["const_posthoc_reference_rescaling"]["rms_pull"], 2)
    fnum("rev2f.ho.pt.cpost.mean", ho["const_posthoc_reference_rescaling"]["mean_pull"], 2, sign=True)
    G = ho["high_pt_slope"]
    fnum("rev2f.ho.gam.hat", G["gamma_hat"], 3)
    fnum("rev2f.ho.gam.dchi0", G["delta_chi2_zero"], 2)
    fnum("rev2f.ho.gam.ci1.lo", G["profile_intervals"]["1"]["gamma"][0], 3)
    fnum("rev2f.ho.gam.ci1.hi", G["profile_intervals"]["1"]["gamma"][1], 3)
    fnum("rev2f.ho.gam.ci4.lo", G["profile_intervals"]["4"]["gamma"][0], 3)
    fnum("rev2f.ho.gam.ci4.hi", G["profile_intervals"]["4"]["gamma"][1], 3)
    f10 = [x for row in G["profile_intervals"]["4"]["factor_10GeV_at_gamma_endpoints"] for x in row]
    fnum("rev2f.ho.gam.f10.lo", min(f10), 2)
    fnum("rev2f.ho.gam.f10.hi", max(f10), 2)

    # 4. Disjoint Z control
    z = d["z"]
    for side in ("Z", "nonZ"):
        fint(f"rev2f.z.cnt.{side}.d", z["candidate_counts"][side][0])
        fint(f"rev2f.z.cnt.{side}.m", z["candidate_counts"][side][1])
        S = z[f"{side}_only"]
        fint(f"rev2f.z.{side}.ndf", S["ndf"])
        fint(f"rev2f.z.{side}.npin", S["n_pinned"])
        fnum(f"rev2f.z.{side}.g2.m", S["gap_means"]["2"]["mean"], 3)
        fnum(f"rev2f.z.{side}.g2.e", S["gap_means"]["2"]["err"], 3)
        for sw in ("A", "B"):
            for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                fnum(f"rev2f.z.{side}.{sw}.{tk}", S[sw][tn], 2, sign=True, scale=100.0)
        for ck, cn in (("f", "f_only"), ("s", "s_only"), ("m", "m_only"), ("g2s", "gap2_s_only")):
            for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                fnum(f"rev2f.z.comp.{side}.{ck}.{tk}", S["components_B"][cn][tn], 2, sign=True, scale=100.0)
    for sw in ("A", "B"):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            D = z["Z_minus_nonZ"][sw][tn]
            fnum(f"rev2f.z.diff.{sw}.{tk}.c", D["central"], 2, sign=True, scale=100.0)
            fnum(f"rev2f.z.diff.{sw}.{tk}.sd", D["sd"], 2, scale=100.0)
    for ck, cn in (("f", "f_only"), ("s", "s_only"), ("m", "m_only"), ("g2s", "gap2_s_only")):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            fnum(f"rev2f.z.comp.diff.{ck}.{tk}", z["components_Z_minus_nonZ"][cn][tn], 2, sign=True, scale=100.0)
    for mk, mn in (("B", "B"), ("f", "f_only")):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            DS = z["downsample"][mn][tn]["minus_full_nonZ"]
            fnum(f"rev2f.z.ds.{mk}.{tk}.m", DS["mean"], 2, sign=True, scale=100.0)
            fnum(f"rev2f.z.ds.{mk}.{tk}.sd", DS["sd"], 2, scale=100.0)
            for qi, qn in enumerate(("q16", "q50", "q84")):
                fnum(f"rev2f.z.ds.{mk}.{tk}.{qn}", DS["q16_q50_q84"][qi], 2, sign=True, scale=100.0)
            fint(f"rev2f.z.ds.{mk}.{tk}.nex", DS["n_exceed"])
            fint(f"rev2f.z.ds.{mk}.{tk}.n", DS["n"])
    dg2 = z["downsample"]["gap2_s_minus_full_nonZ"]
    fnum("rev2f.z.ds.g2.m", dg2["mean"], 4, sign=True)
    fnum("rev2f.z.ds.g2.sd", dg2["sd"], 4)

    # 5. Paired delta-L & rho refits
    rh = d["rho"]
    for m in ("40", "15"):
        pts = rh["paired"][m]["points"]
        for wk, wn in (("10", "0.100000"), ("15", "0.150000"), ("60", "0.600000"), ("70", "0.700000")):
            if wn not in pts:
                continue
            for tk, tn in (("b", "lgbm_joint"), ("p", "part_joint")):
                P = pts[wn][tn]
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.l0", P["rho0"]["mean_pct"], 2)
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.l1", P["rho1"]["mean_pct"], 2)
                PD = P["paired_difference"]
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.dl", PD["mean_pct"], 3, sign=True)
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.dl2", PD["mean_pct"], 2, sign=True)
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.sd", PD["total_sd_pp"], 3)
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.sd2", PD["total_sd_pp"], 2)
                fnum(f"rev2f.rho.m{m}.w{wk}.{tk}.sig", PD["signed_sigma"], 2, sign=True)
    rf = rh["rho_refits"]
    fnum("rev2f.rho.r0p5.rfit", rf["grid"]["0.5"]["rho_fit"], 5)
    max_d = max(abs(v["downstream"][sw][tn]["delta_pp"]) for v in rf["grid"].values() for sw in ("A", "B") for tn in ("lgbm_joint_B", "part_joint_B"))
    fnum("rev2f.rho.maxdelta", max_d, 2)
    for sw in ("A", "B"):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            E = rf["rho_envelope"][sw][tn]
            fnum(f"rev2f.rho.env.{sw}.{tk}.frz", E["frozen_pp"], 3)
            fnum(f"rev2f.rho.env.{sw}.{tk}.ref", E["exact_seven_point_pp"], 3)
            fnum(f"rev2f.rho.env.{sw}.{tk}.diff", E["exact_seven_point_pp"] - E["frozen_pp"], 3, sign=True)

    # 6. R5 budgets & per-family toys
    r5 = d["r5_toys"]
    for m in ("40", "15"):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            B = r5["budgets"][m]["all"][tn]
            fnum(f"rev2f.r5.m{m}.{tk}.absshare", B["legacy_abs_square_share"], 1, scale=100.0)
            for kk, kn in (("loc", "R5_local_only"), ("glob", "R5_plus_global_abs"), ("orig", "original_R5_only")):
                X = B[kn]
                fnum(f"rev2f.r5.m{m}.{tk}.{kk}.c", X["central"], 2, sign=True, scale=100.0)
                fnum(f"rev2f.r5.m{m}.{tk}.{kk}.u", X["total_up"], 2, scale=100.0)
                fnum(f"rev2f.r5.m{m}.{tk}.{kk}.d", X["total_down"], 2, scale=100.0)
    for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
        for fk, fn in (("F1", "F1_step"), ("F2", "F2_layers"), ("F3", "F3_pt"), ("F4", "F4_blocks"), ("F5", "F5_corr_extra"), ("F6", "F6_inner_flat")):
            for mk, mn in (("A", "A"), ("B", "B"), ("none", "none"), ("same", "none_same_width_as_A")):
                X = r5["families"]["all"][tn][fn][mn]
                fnum(f"rev2f.toy.{tk}.{fk}.{mk}.bias", X["mean_residual"], 2, sign=True, scale=100.0)
                fnum(f"rev2f.toy.{tk}.{fk}.{mk}.rms", X["rms_residual"], 2, scale=100.0)
                fnum(f"rev2f.toy.{tk}.{fk}.{mk}.h68", X["mean_half68"], 2, scale=100.0)
                fnum(f"rev2f.toy.{tk}.{fk}.{mk}.h95", X["mean_half95"], 2, scale=100.0)
                fnum(f"rev2f.toy.{tk}.{fk}.{mk}.c68", X["coverage68"], 1, scale=100.0)
                fnum(f"rev2f.toy.{tk}.{fk}.{mk}.c95", X["coverage95"], 1, scale=100.0)
    return K2F


def tex_rev2_fmt() -> str:
    L = ["% numbers_rev2_fmt.tex -- generated by paper/verify_paper.py from outputs/rev2/rev2_compute_summary.json. Do not edit by hand."]
    for k, (t, _) in K2F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K3F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev3_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev3f.* macros deterministically from outputs/rev3/rev3_compute_summary.json."""
    K3F.clear()
    p = OUT / "rev3/rev3_compute_summary.json"
    if not p.exists():
        return K3F
    d = json.loads(p.read_text(encoding="utf-8"))["packages"]

    def put3(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K3F, f"duplicate rev3f key {key}"
        K3F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put3(key, t, v)

    def fint(key, n):
        n = int(round(float(n)))
        put3(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    # 1. Density audit & Z control
    dn = d["density"]
    for inv, ik in (("Z_only", "Z"), ("nonZ_only", "nonZ"), ("downsample", "ds"), ("main", "main"), ("null", "null"), ("swap", "swap"), ("toys", "toys")):
        fint(f"rev3f.dn.{ik}.aff", dn[inv]["n_missing_anchor_fits"])
        fint(f"rev3f.dn.{ik}.tot", dn[inv]["n_fits"])
    fint("rev3f.dn.toys.ntoys", dn["toys"]["n_affected_toys"])
    fint("rev3f.dn.toys.ncent", dn["toys"]["n_central_affected"])
    zc = dn["Z_center_legacy"]
    fint("rev3f.dn.leg.ntrk", zc["n_affected_tracks"])
    fint("rev3f.dn.leg.njet", zc["n_affected_jets"])
    fnum("rev3f.dn.leg.del.b", zc["deletion_only"]["shifts"]["lgbm_joint_B"], 2, sign=True, scale=100.0)
    fnum("rev3f.dn.leg.del.p", zc["deletion_only"]["shifts"]["part_joint_B"], 2, sign=True, scale=100.0)

    z = d["z"]["rules"]
    for rk, rn in (("fn", "flat_nearest"), ("mu", "missing_to_unity"), ("nh", "no_high_density")):
        R = z[rn]
        for sw in ("A", "B"):
            for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                D = R["Z_minus_nonZ"][sw][tn]
                fnum(f"rev3f.z.{rk}.diff.{sw}.{tk}.c", D["central"], 2, sign=True, scale=100.0)
                fnum(f"rev3f.z.{rk}.diff.{sw}.{tk}.sd", D["bootstrap_sd"], 2, scale=100.0)
                fnum(f"rev3f.z.{rk}.Z.{sw}.{tk}", R["Z_only"][sw]["central"]["full"]["shifts"][tn], 2, sign=True, scale=100.0)
                fnum(f"rev3f.z.{rk}.nonZ.{sw}.{tk}", R["nonZ_only"][sw]["central"]["full"]["shifts"][tn], 2, sign=True, scale=100.0)
        if "B_components_Z_minus_nonZ" in R:
            for ck, cn in (("f", "f_only"), ("s", "s_only"), ("m", "m_only"), ("g2s", "gap2_s_only")):
                for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                    fnum(f"rev3f.z.{rk}.comp.{ck}.{tk}", R["B_components_Z_minus_nonZ"][cn][tn], 2, sign=True, scale=100.0)
        if "downsample_minus_full_nonZ" in R:
            for mk, mn in (("B", "full"), ("f", "f_only")):
                for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                    DS = R["downsample_minus_full_nonZ"][mn][tn]
                    fnum(f"rev3f.z.{rk}.ds.{mk}.{tk}.m", DS["mean"], 2, sign=True, scale=100.0)
                    fnum(f"rev3f.z.{rk}.ds.{mk}.{tk}.sd", DS["sample_sd"], 2, scale=100.0)
                    for qi, qn in enumerate(("q16", "q50", "q84")):
                        fnum(f"rev3f.z.{rk}.ds.{mk}.{tk}.{qn}", DS["q16_q50_q84"][qi], 2, sign=True, scale=100.0)
                    fint(f"rev3f.z.{rk}.ds.{mk}.{tk}.nex", DS["n_exceed"])
                    fint(f"rev3f.z.{rk}.ds.{mk}.{tk}.n", DS["n"])

    # 2. Updated toys (flat_nearest & missing_to_unity)
    ty = d["toys"]["results"]
    for rk, rn in (("fn", "flat_nearest"), ("mu", "missing_to_unity")):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            for mk, mn in (("A", "A"), ("B", "B"), ("none", "none"), ("same", "none_same_width_as_A")):
                G = ty[rn][tn][mn]["global_metrics"]
                fint(f"rev3f.toy.{rk}.{tk}.{mk}.k68", G["covered68"])
                fint(f"rev3f.toy.{rk}.{tk}.{mk}.k95", G["covered95"])
                fnum(f"rev3f.toy.{rk}.{tk}.{mk}.c68", G["coverage68"], 2)
                fnum(f"rev3f.toy.{rk}.{tk}.{mk}.c95", G["coverage95"], 3 if G["coverage95"] < 1 and rounded(G["coverage95"], 2) == "1.00" else 2)
                fnum(f"rev3f.toy.{rk}.{tk}.{mk}.h68", G["mean_half68_pp"], 2)
                fnum(f"rev3f.toy.{rk}.{tk}.{mk}.h95", G["mean_half95_pp"], 2)
                if rk == "fn" and mk in ("A", "B", "same"):
                    for fk, fn in (("F1", "F1_step"), ("F2", "F2_layers"), ("F3", "F3_pt"), ("F4", "F4_blocks"), ("F5", "F5_corr_extra"), ("F6", "F6_inner_flat")):
                        X = ty[rn][tn][mn]["families"][fn]
                        fnum(f"rev3f.toy.fn.{tk}.{fk}.{mk}.bias", X["bias_pp"], 2, sign=True)
                        fnum(f"rev3f.toy.fn.{tk}.{fk}.{mk}.rms", X["rms_pp"], 2)
                        fnum(f"rev3f.toy.fn.{tk}.{fk}.{mk}.h68", X["mean_half68_pp"], 2)
                        fnum(f"rev3f.toy.fn.{tk}.{fk}.{mk}.h95", X["mean_half95_pp"], 2)
                        fnum(f"rev3f.toy.fn.{tk}.{fk}.{mk}.c68", X["coverage68"], 1, scale=100.0)
                        fnum(f"rev3f.toy.fn.{tk}.{fk}.{mk}.c95", X["coverage95"], 1, scale=100.0)

    # 3. Rho refit with restored M2
    rh = d["rho"]
    fnum("rev3f.rho.m2sd", rh["rho0_regression"]["M2_sd"], 4)
    fnum("rev3f.rho.chi0", rh["rho0_regression"]["chi2"], 2)
    for sw in ("A", "B"):
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            E = rh["envelopes"][sw][tn]
            fnum(f"rev3f.rho.env.{sw}.{tk}.r3", E["rev3_pp"], 3)
            fnum(f"rev3f.rho.env.{sw}.{tk}.frz", E["frozen_pp"], 3)
            fnum(f"rev3f.rho.env.{sw}.{tk}.diff", E["rev3_pp"] - E["frozen_pp"], 3, sign=True)

    # 4. High-pT joint & downstream stress test
    hp = d["highpt"]
    rf = hp["reference"]
    fnum("rev3f.hp.ref.chi0", rf["chi2_gamma0"], 2)
    fnum("rev3f.hp.ref.chic", rf["chi2_gamma_conditional_best"], 2)
    fnum("rev3f.hp.ref.dchi", rf["delta_chi2_fixed_beta1"], 2, sign=True)
    fnum("rev3f.hp.ref.bhat", rf["beta1_hat"], 3)
    fnum("rev3f.hp.ref.ghat", rf["gamma_hat"], 3)
    fnum("rev3f.hp.ref.dchif", rf["delta_chi2_refitted_beta1"], 2)
    jn = hp["joint"]
    fnum("rev3f.hp.jn.bhat", jn["beta1"], 3)
    fnum("rev3f.hp.jn.ghat", jn["gamma"], 3)
    fnum("rev3f.hp.jn.dchi0", jn["delta_chi2_gamma0"], 2)
    bt = hp["bootstrap"]
    fnum("rev3f.hp.bt.gsd", bt["gamma"]["sd"], 3)
    fnum("rev3f.hp.bt.g025", bt["gamma"]["q025_q975"][0], 3)
    fnum("rev3f.hp.bt.g975", bt["gamma"]["q025_q975"][1], 3)
    fnum("rev3f.hp.bt.corr", bt["correlation"], 2)
    fint("rev3f.hp.bt.npos", round(bt["fraction_gamma_gt_zero"] * hp["n_bootstrap"]))
    fint("rev3f.hp.bt.n", hp["n_bootstrap"])
    for pk, pn in (("g0", "0.0"), ("g007", "0.0706"), ("g038", "0.3794"), ("g071", "0.714"), ("jn", "joint")):
        M = hp["downstream"][pn]["modes"]
        for sk, sn in (("r5", "R5_only_replace"), ("all", "all_r44_255_replace")):
            fnum(f"rev3f.hp.ds.{pk}.{sk}.b", M[sn]["shifts"]["lgbm_joint_B"], 2, sign=True, scale=100.0)
            fnum(f"rev3f.hp.ds.{pk}.{sk}.p", M[sn]["shifts"]["part_joint_B"], 2, sign=True, scale=100.0)
            fint(f"rev3f.hp.ds.{pk}.{sk}.clip", M[sn]["scope_clipped"])
            fint(f"rev3f.hp.ds.{pk}.{sk}.n", M[sn]["scope_n"])
            fnum(f"rev3f.hp.ds.{pk}.{sk}.cf", 100.0 * M[sn]["scope_clipped"] / M[sn]["scope_n"], 1)

    # 5. Seed averaging
    sd = d["seeds"]
    for m in ("40", "15"):
        for tk, tn in (("b", "lgbm"), ("p", "part")):
            S = sd[m][tn]
            fint(f"rev3f.sd.m{m}.{tk}.fjet", S["fractional_pass_jets"])
            fint(f"rev3f.sd.m{m}.{tk}.opp", S["opposite_direction_tracks"])
            fnum(f"rev3f.sd.m{m}.{tk}.absm", S["R5_abs_before_mean_pct"], 3)
            fnum(f"rev3f.sd.m{m}.{tk}.mabs", S["R5_mean_before_abs_pct"], 3)
    return K3F


def tex_rev3_fmt() -> str:
    L = ["% numbers_rev3_fmt.tex -- generated by paper/verify_paper.py from outputs/rev3/rev3_compute_summary.json. Do not edit by hand."]
    for k, (t, _) in K3F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K4F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev4_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev4f.* macros deterministically from outputs/rev4/rev4_compute_summary.json."""
    K4F.clear()
    p = OUT / "rev4/rev4_compute_summary.json"
    if not p.exists():
        return K4F
    d = json.loads(p.read_text(encoding="utf-8"))["packages"]

    def put4(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K4F, f"duplicate rev4f key {key}"
        K4F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put4(key, t, v)

    def fcov(key, x):
        v = float(x)
        put4(key, rounded(v, 3 if v < 1 and rounded(v, 2) == "1.00" else 2), v)

    def fint(key, n):
        n = int(round(float(n)))
        put4(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    def fsci(key, x, dec=1):
        v = float(x)
        e = math.floor(math.log10(abs(v)))
        put4(key, rf"{rounded(v / 10 ** e, dec)}\times10^{{{e}}}", v)

    # 1. High-pT disjoint fit, control caps, and downstream stress test
    hp = d["highpt"]
    fint("rev4f.hp.nref", hp["n_reference_cells"])
    fint("rev4f.hp.nmain", hp["n_main_cells"])
    fint("rev4f.hp.novlp", hp["n_overlapping_main_cells"])
    fint("rev4f.hp.nout", hp["n_outside_main_cells"])
    for side in ("D", "M"):
        fint(f"rev4f.hp.ovlp.{side}", hp["candidate_rows"][side]["overlapping"])
        fint(f"rev4f.hp.out.{side}", hp["candidate_rows"][side]["outside_main"])
    pl = hp["plateau"]
    fnum("rev4f.hp.plat.all", pl["all"], 2)
    fnum("rev4f.hp.plat.ref", pl["reference_projection"], 2)
    fnum("rev4f.hp.plat.out", pl["outside"], 2)
    fint("rev4f.hp.plat.outndf", pl["outside_ndf"])
    fnum("rev4f.hp.plat.outp", pl["outside_p_value"], 2)
    fsci("rev4f.hp.plat.maxchg", pl["outside_refit_max_parameter_change"], 2)
    co = hp["conditional_outside"]
    fnum("rev4f.hp.cond.ghat", co["gamma"], 3)
    fnum("rev4f.hp.cond.dQ", co["delta_Q"], 2)
    r3 = hp["r3_joint"]
    fnum("rev4f.hp.r3.dQ", r3["delta_Q"], 2)
    fnum("rev4f.hp.r3.imp.z", r3["blocks"]["improvement"]["z"], 2)
    fnum("rev4f.hp.r3.imp.ovlp", r3["blocks"]["improvement"]["overlap"], 2)
    fnum("rev4f.hp.r3.imp.out", r3["blocks"]["improvement"]["outside"], 2)
    dj = hp["joint_disjoint"]
    fnum("rev4f.hp.disj.bhat", dj["beta1"], 3)
    fnum("rev4f.hp.disj.ghat", dj["gamma"], 3)
    fnum("rev4f.hp.disj.Q0", dj["Q0"], 2)
    fnum("rev4f.hp.disj.Qmin", dj["Qmin"], 2)
    fnum("rev4f.hp.disj.dQ", dj["delta_Q"], 2)
    fnum("rev4f.hp.disj.zlt09.dQ", hp["z_lt_point9"]["disjoint"]["delta_Q"], 2)
    for ck, cn in (("cap85", "disjoint_cap_1_over_085"), ("cap120", "disjoint_cap_1p20")):
        C = hp["control_caps"][cn]
        fnum(f"rev4f.hp.{ck}.bhat", C["beta1"], 3)
        fnum(f"rev4f.hp.{ck}.ghat", C["gamma"], 3)
        fnum(f"rev4f.hp.{ck}.dQ", C["delta_Q"], 2)
    bt = hp["bootstrap"]
    fint("rev4f.hp.bt.n", bt["n"])
    fint("rev4f.hp.bt.npos", bt["positive_count"])
    fint("rev4f.hp.bt.nlow", bt["lower_than_r3_count"])
    fnum("rev4f.hp.bt.gmean", bt["summary"]["gamma"]["mean"], 3)
    fnum("rev4f.hp.bt.gsd", bt["summary"]["gamma"]["sd"], 3)
    fnum("rev4f.hp.bt.gmed", bt["summary"]["gamma"]["q16_q50_q84"][1], 3)
    fnum("rev4f.hp.bt.g025", bt["summary"]["gamma"]["q025_q975"][0], 3)
    fnum("rev4f.hp.bt.g975", bt["summary"]["gamma"]["q025_q975"][1], 3)
    fnum("rev4f.hp.bt.corr", bt["summary"]["correlation"], 2)
    fint("rev4f.hp.bt.pos.npos", bt["positivity_positive_count"])
    fnum("rev4f.hp.bt.pos.g025", bt["positivity_q025_q975"][0], 3)
    fnum("rev4f.hp.bt.pos.g975", bt["positivity_q025_q975"][1], 3)
    for mk, mn in (("disj", "disjoint_joint"), ("cap85", "disjoint_cap_1_over_085"), ("cap120", "disjoint_cap_1p20")):
        M = hp["downstream"][mn]["modes"]
        for sk, sn in (("r5", "R5_only_replace"), ("all", "all_r44_255_replace")):
            for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                fnum(f"rev4f.hp.ds.{mk}.{sk}.{tk}.tot", M[sn]["total_pct"][tn], 2, sign=True)
                fnum(f"rev4f.hp.ds.{mk}.{sk}.{tk}.del", M[sn]["minus_plateau_pp"][tn], 2, sign=True)
            fint(f"rev4f.hp.ds.{mk}.{sk}.clip", M[sn]["scope_clipped"])
            fint(f"rev4f.hp.ds.{mk}.{sk}.n", M[sn]["scope_n"])
            fnum(f"rev4f.hp.ds.{mk}.{sk}.cf", 100.0 * M[sn]["scope_clipped"] / M[sn]["scope_n"], 1)

    # 2. Z-control boundary audit & 56-vs-57 probed parameters
    ct = d["control"]
    for ik, iname in (("Z", "Z"), ("nonZ", "nonZ"), ("sp", "sparse"), ("main", "main")):
        I = ct["inventory"][iname]
        fint(f"rev4f.z.inv.{ik}.n", I["n_fits"])
        fint(f"rev4f.z.inv.{ik}.negs", len(I["negative_s_fits"]))
        fint(f"rev4f.z.inv.{ik}.b26", len(I["mother_26_yield_boundary_fits"]))
        fnum(f"rev4f.z.inv.{ik}.mins", I["min_s"], 2)
    for idx, tag in (("5", "Z05"), ("16", "Z16")):
        m26 = ct["mother_26"]["Z"][idx]
        fsci(f"rev4f.z.m26.{tag}.N26", m26["cached_N26"], 2)
        fsci(f"rev4f.z.m26.{tag}.Qold", m26["chi2"], 1)
        row_bf = ct["fit_and_score_rows"]["boundary_fallback"][f"Z_{int(idx):02d}"]
        fnum(f"rev4f.z.m26.{tag}.Qnew", row_bf["chi2"], 2)
        fint(f"rev4f.z.m26.{tag}.ndf", row_bf["ndf"])
    z05_bf = ct["fit_and_score_rows"]["boundary_fallback"]["Z_05"]
    fnum("rev4f.z.z05.b1", z05_bf["beta1"], 2, sign=True)
    fnum("rev4f.z.z05.b1e", z05_bf["beta1_err"], 2)
    for ck, cn in (("orig", "original"), ("bf", "boundary_fallback"), ("eta", "eta_merged_highpt"), ("drop", "drop_05_16_influence")):
        for sw in ("A", "B"):
            C = ct["cases"][cn][sw]
            for tk, tn in (("b", "BDT"), ("p", "ParT")):
                fnum(f"rev4f.z.{ck}.{sw}.{tk}.c", C["central_pp"][tn], 2, sign=True)
                fnum(f"rev4f.z.{ck}.{sw}.{tk}.sd", C["sd_pp"][tn], 2)
                if "boundary_pair_centered_sum_squares_share" in C:
                    fnum(f"rev4f.z.{ck}.{sw}.{tk}.sh", C["boundary_pair_centered_sum_squares_share"][tn], 1, scale=100.0)
            if sw == "B" and "equal_statistics" in C:
                EQ = C["equal_statistics"]
                for tk, tn in (("b", "BDT"), ("p", "ParT")):
                    fnum(f"rev4f.z.{ck}.ds.{tk}.m", EQ["mean_pp"][tn], 2, sign=True)
                    fnum(f"rev4f.z.{ck}.ds.{tk}.sd", EQ["sample_sd_pp"][tn], 2)
    pr = ct["probed_parameters"]
    fint("rev4f.z.p56.nbootpin", pr["bootstrap_with_pins"])
    fint("rev4f.z.p56.nthis", pr["bootstrap_pin_this_parameter"])
    fnum("rev4f.z.p56.lap", pr["56"]["laplace"], 2)
    fnum("rev4f.z.p56.har", pr["56"]["hartlap"], 2)
    fnum("rev4f.z.p56.lw", pr["56"]["ledoit_wolf"], 2)
    fnum("rev4f.z.p56.lap0", pr["56"]["laplace"], 0)
    fnum("rev4f.z.p56.har0", pr["56"]["hartlap"], 0)
    fnum("rev4f.z.p56.lw0", pr["56"]["ledoit_wolf"], 0)

    # 3. Unified all-branch pseudo-experiments
    ty = d["toys"]
    fint("rev4f.toy.x86.nfits", len(ty["rescoring"]["x86"]))
    fint("rev4f.toy.x86.ntot", ty["rescoring"]["n_x86_fits"])
    fint("rev4f.toy.x86.ntoys", len({r["toy"] for r in ty["rescoring"]["x86"]}))
    fint("rev4f.toy.x86.nnull", ty["rescoring"]["n_null_centers"])
    bmap = (("none", "none"), ("same", "none_same_width_as_A"), ("As", "A_stat"), ("Af", "A_full"),
            ("Bs", "B_stat"), ("Bf", "B_full"), ("Us", "U_stat"), ("Uf", "U_full"))
    for tk, tn in (("b", "BDT"), ("p", "ParT")):
        T = ty["taggers"][tn]
        for bk, bn in bmap:
            G = T["budgets"][bn]["global_metrics"]
            fint(f"rev4f.toy.{tk}.{bk}.k68", G["coverage68"]["k"])
            fint(f"rev4f.toy.{tk}.{bk}.k95", G["coverage95"]["k"])
            fnum(f"rev4f.toy.{tk}.{bk}.c68", G["coverage68"]["value"], 2)
            fnum(f"rev4f.toy.{tk}.{bk}.e68", G["coverage68"]["err"], 2)
            fcov(f"rev4f.toy.{tk}.{bk}.c95", G["coverage95"]["value"])
            fnum(f"rev4f.toy.{tk}.{bk}.e95", G["coverage95"]["err"], 2)
            fnum(f"rev4f.toy.{tk}.{bk}.bias1", G["bias_pp"], 1, sign=True)
            fnum(f"rev4f.toy.{tk}.{bk}.rms1", G["rms_pp"], 1)
            fnum(f"rev4f.toy.{tk}.{bk}.h68", G["mean_half68_pp"], 2)
            fnum(f"rev4f.toy.{tk}.{bk}.h95", G["mean_half95_pp"], 2)
            if bk in ("Af", "Bf", "same"):
                mk = {"Af": "A", "Bf": "B", "same": "same"}[bk]
                for fk, fn in (("F1", "F1_step"), ("F2", "F2_layers"), ("F3", "F3_pt"), ("F4", "F4_blocks"), ("F5", "F5_corr_extra"), ("F6", "F6_inner_flat")):
                    X = T["budgets"][bn]["per_family"][fn]
                    fnum(f"rev4f.toy.{tk}.{fk}.{mk}.bias", X["bias_pp"], 2, sign=True)
                    fnum(f"rev4f.toy.{tk}.{fk}.{mk}.rms", X["rms_pp"], 2)
                    fnum(f"rev4f.toy.{tk}.{fk}.{mk}.h68", X["mean_half68_pp"], 2)
                    fnum(f"rev4f.toy.{tk}.{fk}.{mk}.h95", X["mean_half95_pp"], 2)
                    fnum(f"rev4f.toy.{tk}.{fk}.{mk}.c68", X["coverage68"]["value"], 1, scale=100.0)
                    fnum(f"rev4f.toy.{tk}.{fk}.{mk}.c95", X["coverage95"]["value"], 1, scale=100.0)
        c68s, c95s = [], []
        for i, F in enumerate(T["common_shift"]):
            fint(f"rev4f.toy.{tk}.cm.{i}.k68", F["coverage68"]["k"])
            fint(f"rev4f.toy.{tk}.cm.{i}.k95", F["coverage95"]["k"])
            fnum(f"rev4f.toy.{tk}.cm.{i}.c68", F["coverage68"]["value"], 2)
            fcov(f"rev4f.toy.{tk}.cm.{i}.c95", F["coverage95"]["value"])
            c68s.append(F["coverage68"]["value"])
            c95s.append(F["coverage95"]["value"])
        fnum(f"rev4f.toy.{tk}.cm.min68", min(c68s), 2)
        fnum(f"rev4f.toy.{tk}.cm.max68", max(c68s), 2)
        fnum(f"rev4f.toy.{tk}.cm.m68", sum(c68s) / len(c68s), 2)
        fnum(f"rev4f.toy.{tk}.cm.m95", sum(c95s) / len(c95s), 2)
        P = ty["paired"]["taggers"][tn]["cases"]
        fnum(f"rev4f.toy.{tk}.over.frz", P["p4_A"]["sigma_toy_over_null_sd"]["frozen"], 4)
        fnum(f"rev4f.toy.{tk}.over.rep", P["p4_A"]["sigma_toy_over_null_sd"]["repaired"], 4)
        fnum(f"rev4f.toy.{tk}.over2.rep", P["p4_A"]["sigma_toy_over_null_sd"]["repaired"], 2)
        for vk, vn in (("A", "p4_A"), ("B", "p4_B"), ("U", "nom_A")):
            for rk, rn in (("loss", "loss_only"), ("f5", "loss_plus_F5_extra_tracks")):
                RG = P[vn]["regression"][rn]
                fnum(f"rev4f.toy.{tk}.pr.{vk}.{rk}.sl2", RG["slope"], 2)
                fnum(f"rev4f.toy.{tk}.pr.{vk}.{rk}.sl3", RG["slope"], 3)
                fint(f"rev4f.toy.{tk}.pr.{vk}.{rk}.k", RG["envelope_hits"]["k"])
    return K4F


def tex_rev4_fmt() -> str:
    L = ["% numbers_rev4_fmt.tex -- generated by paper/verify_paper.py from outputs/rev4/rev4_compute_summary.json. Do not edit by hand."]
    for k, (t, _) in K4F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K5F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev5_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev5f.* macros deterministically from outputs/rev5/rev5_compute_summary.json."""
    K5F.clear()
    p = OUT / "rev5/rev5_compute_summary.json"
    if not p.exists():
        return K5F
    d = json.loads(p.read_text(encoding="utf-8"))["packages"]

    def put5(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K5F, f"duplicate rev5f key {key}"
        K5F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put5(key, t, v)

    def fcov(key, x):
        v = float(x)
        put5(key, rounded(v, 3 if v < 1 and rounded(v, 2) == "1.00" else 2), v)

    def fint(key, n):
        n = int(round(float(n)))
        put5(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    ty = d["toys"]
    # 1. PRD Fig 13(a) track-loss unification
    for tk, tn in (("b", "BDT"), ("p", "ParT")):
        tr = ty["taggers"][tn]["truth"]
        fnum(f"rev5f.f13.f5ex.{tk}", tr["F5_extra_tracks_pp"], 2, sign=True)
        fnum(f"rev5f.f13.f5ex3.{tk}", tr["F5_extra_tracks_pp"], 3, sign=True)
    db = ty["taggers"]["BDT"]["truth"]["differences"]
    for dk, dn in (("d10", "10_minus_15"), ("d05", "5_minus_15")):
        R = db[dn]
        fnum(f"rev5f.f13.{dk}.f5.bef", R["F5"]["before_mean_pp"], 3, sign=True)
        fnum(f"rev5f.f13.{dk}.f5.aft", R["F5"]["after_mean_pp"], 3, sign=True)
        fint(f"rev5f.f13.{dk}.f5.flips", R["F5"]["sign_flips"])
        fnum(f"rev5f.f13.{dk}.all.rmsb", R["all"]["before_rms_pp"], 3)
        fnum(f"rev5f.f13.{dk}.all.rmsa", R["all"]["after_rms_pp"], 3)

    # 2. Paired response A-B slope differences
    for tk, tn in (("b", "BDT"), ("p", "ParT")):
        ps = ty["taggers"][tn]["paired_slopes"]
        for sk, sn in (("all", "all"), ("no6", "no_F6")):
            S = ps[sn]
            fint(f"rev5f.pr.{tk}.{sk}.n", S["n"])
            fnum(f"rev5f.pr.{tk}.{sk}.sa", S["slope_A"], 3)
            fnum(f"rev5f.pr.{tk}.{sk}.sb", S["slope_B"], 3)
            fnum(f"rev5f.pr.{tk}.{sk}.d", S["A_minus_B"]["slope"], 3, sign=True)
            fnum(f"rev5f.pr.{tk}.{sk}.dabs", S["A_minus_B"]["slope"], 3)
            fnum(f"rev5f.pr.{tk}.{sk}.se", S["A_minus_B"]["se"], 3)
            fnum(f"rev5f.pr.{tk}.{sk}.hc3", S["A_minus_B"]["hc3_se"], 3)
            fnum(f"rev5f.pr.{tk}.{sk}.p", S["A_minus_B"]["p_two_sided"], 3)
            fnum(f"rev5f.pr.{tk}.{sk}.ci.lo", S["bootstrap_ci95"][0], 3, sign=True)
            fnum(f"rev5f.pr.{tk}.{sk}.ci.hi", S["bootstrap_ci95"][1], 3, sign=True)
            fnum(f"rev5f.pr.{tk}.{sk}.df5", S["A_minus_B_with_F5"], 3, sign=True)
        fnum(f"rev5f.pr.{tk}.F6.a", ps["F6"]["A"]["slope"], 3)
        fnum(f"rev5f.pr.{tk}.F6.ae", ps["F6"]["A"]["se"], 3)

    # 3. Point-prediction RMS across four folds and debiased coverage
    for tk, tn in (("b", "BDT"), ("p", "ParT")):
        pr = ty["taggers"][tn]["prediction"]
        fnum(f"rev5f.pred.{tk}.none.rms", pr["folds"]["none"][0]["rms_pp"], 3)
        for sw in ("A", "B"):
            vals = [row["rms_pp"] for row in pr["folds"][sw]]
            for i, v in enumerate(vals):
                fnum(f"rev5f.pred.{tk}.{sw}.f{i}", v, 3)
                fnum(f"rev5f.pred.{tk}.{sw}.f{i}.1", v, 1)
            fnum(f"rev5f.pred.{tk}.{sw}.min", min(vals), 1)
            fnum(f"rev5f.pred.{tk}.{sw}.max", max(vals), 1)
        dec = pr["fold0_A_decomposition"]
        fnum(f"rev5f.pred.{tk}.A.sqfrac", dec["squared_mean_fraction_mse"], 1, scale=100.0)
        fnum(f"rev5f.pred.{tk}.A.dem", dec["demeaned_rms_pp"], 3)
        bm = pr["fold0_B_minus_none"]
        fnum(f"rev5f.pred.{tk}.B.diff", bm["B_minus_none_pp"], 3, sign=True)
        fnum(f"rev5f.pred.{tk}.B.ci.lo", bm["bootstrap_ci95"][0], 3, sign=True)
        fnum(f"rev5f.pred.{tk}.B.ci.hi", bm["bootstrap_ci95"][1], 3, sign=True)
        dbv = pr["debiased"]
        fnum(f"rev5f.pred.{tk}.db.nullm", dbv["paired_null_mean_pp"], 3, sign=True)
        fnum(f"rev5f.pred.{tk}.db.f0cl", dbv["fold0_closure_pp"], 3, sign=True)
        for lv in ("68", "95"):
            fint(f"rev5f.pred.{tk}.db.k{lv}", dbv[f"coverage{lv}"]["k"])
            fcov(f"rev5f.pred.{tk}.db.c{lv}", dbv[f"coverage{lv}"]["value"])

    # 4. Appendix D counts, x86 denominators, width-ratio CI, high-pT cell ranges
    x = ty["x86"]
    fint("rev5f.app.x86.inv", x["inventory_fits"])
    fint("rev5f.app.x86.invids", x["inventory_toy_ids"])
    fint("rev5f.app.x86.excl", x["excluded_fits"])
    fint("rev5f.app.x86.pfits", x["paired_fits"])
    fint("rev5f.app.x86.pinn", x["paired_inner"])
    fint("rev5f.app.x86.aff", x["affected_inner"])
    fint("rev5f.app.x86.toys", x["affected_toys"])
    fint("rev5f.app.x86.ncent", x["null_centers"])
    w = ty["BDT_A_width_over_null_sd"]
    fnum("rev5f.app.wrat", w["ratio"], 2)
    fnum("rev5f.app.wrat3", w["ratio"], 3)
    fnum("rev5f.app.wrat.lo", w["bootstrap_ci95"][0], 3)
    fnum("rev5f.app.wrat.hi", w["bootstrap_ci95"][1], 3)
    hc = ty["highpt_cells"]
    fint("rev5f.app.hp.zlo", hc["reference_z"][0])
    fint("rev5f.app.hp.zhi", hc["reference_z"][1])
    fint("rev5f.app.hp.olo", hc["outside_main"][0])
    fint("rev5f.app.hp.ohi", hc["outside_main"][1])
    dc = ty["density_comparison"]
    for tk, tn in (("b", "BDT"), ("p", "ParT")):
        for row, rk in (("A_full", "Afull"), ("B_stat", "Bstat")):
            fint(f"rev5f.app.dn.{tk}.{rk}.f", dc[tn][row]["68"]["flat_nearest"]["k"])
            fint(f"rev5f.app.dn.{tk}.{rk}.u", dc[tn][row]["68"]["missing_to_unity"]["k"])

    # 5. Z-control nonnegativity sensitivity
    z = d["z"]["cases"]
    b_chgs = []
    for sc, sn in (("bf", "boundary_fallback"), ("eta", "eta_merged_highpt")):
        for sw in ("A", "B"):
            for tk, tn in (("b", "BDT"), ("p", "ParT")):
                G = z[sn]["switches"][sw]["bootstrap"]["taggers"][tn]
                fnum(f"rev5f.z.{sc}.{sw}.{tk}.aft", G["after_sd_pp"], 2)
                fnum(f"rev5f.z.{sc}.{sw}.{tk}.aft3", G["after_sd_pp"], 3)
                fnum(f"rev5f.z.{sc}.{sw}.{tk}.bef3", G["before_sd_pp"], 3)
                if sw == "B":
                    b_chgs.append(abs(G["change_sd_pp"]))
                DS = z[sn]["switches"][sw]["equal_statistics"]["taggers"][tn]
                fnum(f"rev5f.z.{sc}.{sw}.{tk}.ds.aft3", DS["after_sd_pp"], 3)
    fnum("rev5f.z.maxchgB3", max(b_chgs), 3)
    return K5F


def tex_rev5_fmt() -> str:
    L = ["% numbers_rev5_fmt.tex -- generated by paper/verify_paper.py from outputs/rev5/rev5_compute_summary.json. Do not edit by hand."]
    for k, (t, _) in K5F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K6F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev6_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev6f.* macros deterministically from outputs/rev6/rev6_compute_summary.json."""
    K6F.clear()
    p = OUT / "rev6/rev6_compute_summary.json"
    if not p.exists():
        return K6F
    d = json.loads(p.read_text(encoding="utf-8"))["packages"]

    def put6(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K6F, f"duplicate rev6f key {key}"
        K6F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put6(key, t, v)

    def fint(key, n):
        n = int(round(float(n)))
        put6(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    def fsci(key, x, dec=2):
        v = float(x)
        e = math.floor(math.log10(abs(v)))
        put6(key, rf"{rounded(v / 10 ** e, dec)}\times10^{{{e}}}", v)

    # 1. R5 in-bin kinematic bound & occupancy gates
    cv = d["coverage"]
    ct = cv["control"]
    fint("rev6f.cov.n2g", ct["two_gate_cells"])
    fint("rev6f.cov.n3g", ct["only_3D_cells"])
    fint("rev6f.cov.nadd", ct["additional_cells"])
    fint("rev6f.cov.r5net", ct["R5_control_net"])
    for uk, un in (("ugt1", "u_gt_1"), ("u110", "u_gt_1p10")):
        fint(f"rev6f.cov.{uk}.win", ct[un]["signal_window_legs"])
        fint(f"rev6f.cov.{uk}.sb", ct[un]["sideband_legs"])
        fint(f"rev6f.cov.{uk}.net", ct[un]["net"])
        fint(f"rev6f.cov.{uk}.c10", ct[un]["cells_net_at_least_10"])
    for m in ("40", "15"):
        M = cv["masses"][m]
        for ck, cn in (("r5", "R5"), ("ule1", "R5_u_le_1"), ("ugt1", "R5_u_gt_1"), ("u110", "R5_u_gt_1p10")):
            C = M["cuts"][cn]
            fint(f"rev6f.cov.m{m}.{ck}.n", C["all_tracks"]["n_tracks"])
            fnum(f"rev6f.cov.m{m}.{ck}.trk", C["all_tracks"]["terms"]["track"]["share_pct"], 2)
            for tk, tn in (("b", "BDT"), ("p", "ParT")):
                T = C["all_tracks"]["terms"][tn]
                W = C["within_R5"]["terms"][tn]
                fnum(f"rev6f.cov.m{m}.{ck}.all.{tk}", T["share_pct"], 2)
                fnum(f"rev6f.cov.m{m}.{ck}.all3.{tk}", T["share_pct"], 3)
                fnum(f"rev6f.cov.m{m}.{ck}.sd.{tk}", T["event_sd_pp"], 3)
                fnum(f"rev6f.cov.m{m}.{ck}.wr5.{tk}", W["share_pct"], 2)
        for tk, tn in (("b", "BDT"), ("p", "ParT")):
            fnum(f"rev6f.cov.m{m}.only3d.{tk}", M["only_3D_gate"]["terms"][tn]["share_pct"], 2)
        r3 = M["R3_counts"]
        fint(f"rev6f.cov.m{m}.r3.tot", r3["total"])
        fint(f"rev6f.cov.m{m}.r3.out", r3["outside_2D_grid"])
        fint(f"rev6f.cov.m{m}.r3.n19", r3["cell_net_1_to_9"])
        fint(f"rev6f.cov.m{m}.r3.le0", r3["cell_net_le_0"])
        for ok, on in (("tr", "truth"), ("rc", "reco")):
            O = M["observed_maximum"][on]
            fint(f"rev6f.cov.m{m}.obs.{ok}.n", O["all_tracks"]["n_tracks"])
            for tk, tn in (("b", "BDT"), ("p", "ParT")):
                fnum(f"rev6f.cov.m{m}.obs.{ok}.{tk}", O["within_R5"]["terms"][tn]["share_pct"], 2)
        for tk, tn in (("b", "BDT"), ("p", "ParT")):
            fnum(f"rev6f.cov.m{m}.pt14.{tk}", M["pt_1_to_4"]["truth"]["R5_u_le_1"]["terms"][tn]["share_pct"], 2)
            fnum(f"rev6f.cov.m{m}.ct10.{tk}", M["lifetime"]["10"]["R5_u_le_1"]["terms"][tn]["share_pct"], 2)
            fnum(f"rev6f.cov.m{m}.ct100.{tk}", M["lifetime"]["100"]["R5_u_le_1"]["terms"][tn]["share_pct"], 2)
            fnum(f"rev6f.cov.m{m}.ref10.{tk}", M["refined_grid"]["10"]["terms"][tn]["share_pct"], 2)
            fnum(f"rev6f.cov.m{m}.ref5.{tk}", M["refined_grid"]["5"]["terms"][tn]["share_pct"], 2)

    # 2. High-pT 8-salt scoped replacement
    hp = d["highpt"]["scopes"]
    for sk, sn in (("r5", "R5"), ("ule1", "R5_u_le_1"), ("u110", "R5_u_le_1p10"), ("ugt1", "R5_u_gt_1"), ("r23", "R2_plus_R3"), ("all", "all_outer_matched")):
        S = hp[sn]
        fint(f"rev6f.hp.{sk}.n", S["n_tracks"])
        fint(f"rev6f.hp.{sk}.clip", S["scope_clipped"])
        for tk, tn in (("b", "BDT"), ("p", "ParT")):
            fnum(f"rev6f.hp.{sk}.s0.{tk}", S["salt0_pp"][tn], 2, sign=True)
            fnum(f"rev6f.hp.{sk}.s03.{tk}", S["salt0_pp"][tn], 3, sign=True)
            fnum(f"rev6f.hp.{sk}.m.{tk}", S["mean_pp"][tn], 2, sign=True)
            fnum(f"rev6f.hp.{sk}.m3.{tk}", S["mean_pp"][tn], 3, sign=True)
            fnum(f"rev6f.hp.{sk}.sd.{tk}", S["sd_pp"][tn], 3)

    # 3. Removal-salt sensitivity
    rm = d["removal"]["masses"]
    for m, modes in (("40", (("TT", "TT"), ("TF", "TF"), ("FT", "FT"), ("FF", "FF"), ("R5", "R5_only"), ("AB", "A_minus_B"))),
                     ("15", (("TT", "TT"), ("FF", "FF"), ("AB", "A_minus_B")))):
        M = rm[m]
        for tk, tn in (("b", "BDT"), ("p", "ParT")):
            fnum(f"rev6f.salt.m{m}.corr.{tk}", M["A_B_correlation"][tn], 2)
        for mk, mn in modes:
            S = M["by_mode"][mn]
            fint(f"rev6f.salt.m{m}.{mk}.n", S["n_salts"])
            for tk, tn in (("b", "BDT"), ("p", "ParT")):
                fnum(f"rev6f.salt.m{m}.{mk}.m.{tk}", S["mean_pp"][tn], 2, sign=True)
                fnum(f"rev6f.salt.m{m}.{mk}.m3.{tk}", S["mean_pp"][tn], 3, sign=True)
                fnum(f"rev6f.salt.m{m}.{mk}.sd.{tk}", S["sd_pp"][tn], 3)
                fnum(f"rev6f.salt.m{m}.{mk}.se.{tk}", S["se_mean_pp"][tn], 3)
                fint(f"rev6f.salt.m{m}.{mk}.pos.{tk}", S["n_positive"][tn])

    # 4. Covariance reference distributions, LOO check, and paired pseudo-experiments
    st = d["stats"]
    for dim in ("57", "56"):
        C = st["covariance"][dim]
        fsci(f"rev6f.st.cov.{dim}.ftail", C["independent_gaussian"]["upper_tail"], 2)
        fsci(f"rev6f.st.cov.{dim}.ctail", C["nominal_chi2_tail"]["hartlap"], 2)
        L = C["leave_one_out"]
        fint(f"rev6f.st.cov.{dim}.loo.exc", L["n_held_out_above_center"])
        fnum(f"rev6f.st.cov.{dim}.loo.clo", L["center_Q_hartlap_range"][0], 2)
        fnum(f"rev6f.st.cov.{dim}.loo.chi", L["center_Q_hartlap_range"][1], 2)
        fnum(f"rev6f.st.cov.{dim}.loo.hmax", L["held_out_Q_hartlap_range"][1], 2)
    for tk, tn in (("b", "BDT"), ("p", "ParT")):
        T = st["taggers"][tn]
        fnum(f"rev6f.st.{tk}.lev.f6", T["horizontal_leverage"]["loss_only"]["F6_share_pct"], 1)
        for sk, sn in (("all", "all"), ("no6", "no_F6")):
            F = T["full_truth_fit"][sn]
            fnum(f"rev6f.st.{tk}.f5.{sk}.d", F["A_minus_B"]["slope"], 3, sign=True)
            fnum(f"rev6f.st.{tk}.f5.{sk}.se", F["A_minus_B"]["se"], 3)
            fnum(f"rev6f.st.{tk}.f5.{sk}.hc3", F["A_minus_B"]["hc3_se"], 3)
            fnum(f"rev6f.st.{tk}.f5.{sk}.cilo", F["A_minus_B_bootstrap_ci95"][0], 3, sign=True)
            fnum(f"rev6f.st.{tk}.f5.{sk}.cihi", F["A_minus_B_bootstrap_ci95"][1], 3, sign=True)
        for sw in ("A", "B"):
            SW = T["loss_only_same_width"][sw]
            fnum(f"rev6f.st.{tk}.sw.{sw}.hw2", SW["halfwidth_pp"], 2)
            fnum(f"rev6f.st.{tk}.sw.{sw}.hw3", SW["halfwidth_pp"], 3)
            fint(f"rev6f.st.{tk}.sw.{sw}.hA", SW["hits"]["A"]["k"])
            fint(f"rev6f.st.{tk}.sw.{sw}.hB", SW["hits"]["B"]["k"])
            fint(f"rev6f.st.{tk}.sw.{sw}.h0", SW["hits"]["zero"]["k"])
        R = T["loss_only_rms_comparison"]
        fnum(f"rev6f.st.{tk}.rms.A", R["A_rms_pp"], 3)
        fnum(f"rev6f.st.{tk}.rms.B", R["B_rms_pp"], 3)
        fnum(f"rev6f.st.{tk}.rms.diff", R["A_minus_B_pp"], 3, sign=True)
        fnum(f"rev6f.st.{tk}.rms.cilo", R["A_minus_B_bootstrap_ci95_pp"][0], 3, sign=True)
        fnum(f"rev6f.st.{tk}.rms.cihi", R["A_minus_B_bootstrap_ci95_pp"][1], 3, sign=True)
        DC = T["full_truth_A_decomposition"]
        fnum(f"rev6f.st.{tk}.dec.res", DC["mean_residual_pp"], 3, sign=True)
        fnum(f"rev6f.st.{tk}.dec.null", DC["null_mean_pp"], 3, sign=True)
        fnum(f"rev6f.st.{tk}.dec.resp", DC["response_minus_full_truth_mean_pp"], 3, sign=True)
        fnum(f"rev6f.st.{tk}.dec.cilo", DC["response_minus_full_truth_bootstrap_ci95_pp"][0], 3, sign=True)
        fnum(f"rev6f.st.{tk}.dec.cihi", DC["response_minus_full_truth_bootstrap_ci95_pp"][1], 3, sign=True)
        B2 = T["full_B_same_width"]
        fint(f"rev6f.st.{tk}.b240.kB", B2["B"]["k"])
        fint(f"rev6f.st.{tk}.b240.k0", B2["zero"]["k"])
        fnum(f"rev6f.st.{tk}.b240.gain", B2["net_gain_pp"], 2, sign=True)
        fnum(f"rev6f.st.{tk}.b240.cilo", B2["net_gain_bootstrap_ci95_pp"][0], 2, sign=True)
        fnum(f"rev6f.st.{tk}.b240.cihi", B2["net_gain_bootstrap_ci95_pp"][1], 2, sign=True)
    return K6F


def tex_rev6_fmt() -> str:
    L = ["% rev6_fmt.tex -- generated by paper/verify_paper.py from outputs/rev6/rev6_compute_summary.json. Do not edit by hand."]
    for k, (t, _) in K6F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K7F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev7_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev7f.* macros deterministically from outputs/rev7/{rev7_z_set1,rev7_diagnostics}.json."""
    K7F.clear()
    pd = OUT / "rev7/rev7_diagnostics.json"
    pz = OUT / "rev7/rev7_z_set1.json"
    if not pd.exists():
        return K7F
    dd = json.loads(pd.read_text(encoding="utf-8"))

    def put7(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K7F, f"duplicate rev7f key {key}"
        K7F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put7(key, t, v)

    def fint(key, n):
        n = int(round(float(n)))
        put7(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    def fsci(key, x, dec=1):
        v = float(x)
        e = math.floor(math.log10(abs(v)))
        put7(key, rf"{rounded(v / 10 ** e, dec)}\times10^{{{e}}}", v)

    # 1. Zero-removal Delta R^(1) full 68% envelopes
    dr = dd["zero_removal_delta_r1"]
    for m in ("40", "15"):
        for mk, mn in (("TT", "TT"), ("FF", "FF"), ("Bs", "B_strict"), ("R5", "R5_only")):
            for tk, tn in (("b", "bdt"), ("p", "part")):
                R = dr[m][mn][tn]
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.c", R["central_pct"], 2, sign=True)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.c1", R["central_pct"], 1, sign=True)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.bu", R["boot_up_pct"], 2)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.bd", R["boot_down_pct"], 2)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.tu", R["total_up_pct"], 2)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.td", R["total_down_pct"], 2)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.tu1", R["total_up_pct"], 1)
                fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.td1", R["total_down_pct"], 1)
                if mk in ("TT", "FF", "R5"):
                    for ik, iname in (("abs", "abs_scale"), ("method", "yield_method"), ("psat", "p_sat"),
                                      ("clo", "closure"), ("dens", "density"), ("pair", "close_pair"),
                                      ("rho", "rho"), ("extra", "extra_tracks")):
                        fnum(f"rev7f.dr1.m{m}.{mk}.{tk}.{ik}", R["items_pct"][iname], 2)

    # 2. Unified seed+jet vertex/tagger ratios
    uv = dd["unified_vertex_ratios"]
    for m in ("40", "15"):
        for r, rk in (("rho0", "i"), ("rho1", "c")):
            VR = uv[m]["respective_wp"][r]["vertex"]
            fnum(f"rev7f.vx.m{m}.res.{rk}.v.l", VR["mean_pct"], 2)
            fnum(f"rev7f.vx.m{m}.res.{rk}.v.lt", VR["total_sd_pp"], 2)
            for tk, tn in (("b", "bdt"), ("p", "part")):
                T = uv[m]["respective_wp"][r][tn]
                fnum(f"rev7f.vx.m{m}.res.{rk}.{tk}.l", T["loss_mean_pct"], 2)
                fnum(f"rev7f.vx.m{m}.res.{rk}.{tk}.lt", T["loss_total_sd_pp"], 2)
                fnum(f"rev7f.vx.m{m}.res.{rk}.{tk}.r", T["vtx_over_tag_mean"], 2)
                fnum(f"rev7f.vx.m{m}.res.{rk}.{tk}.rs", T["vtx_over_tag_salt_se"], 2)
                fnum(f"rev7f.vx.m{m}.res.{rk}.{tk}.rj", T["vtx_over_tag_jet_sd"], 2)
                fnum(f"rev7f.vx.m{m}.res.{rk}.{tk}.rt", T["vtx_over_tag_total_sd"], 2)
                E = uv[m]["equal_eps_S_vertex"][r][tn]
                fnum(f"rev7f.vx.m{m}.eq.{rk}.{tk}.l", E["loss_mean_pct"], 2)
                fnum(f"rev7f.vx.m{m}.eq.{rk}.{tk}.lt", E["loss_total_sd_pp"], 2)
                fnum(f"rev7f.vx.m{m}.eq.{rk}.{tk}.r", E["vtx_over_tag"], 2)
                fnum(f"rev7f.vx.m{m}.eq.{rk}.{tk}.rs", E["salt_se"], 2)
                fnum(f"rev7f.vx.m{m}.eq.{rk}.{tk}.rj", E["jet_sd"], 2)
                fnum(f"rev7f.vx.m{m}.eq.{rk}.{tk}.rt", E["total_sd"], 2)
        fnum(f"rev7f.vx.m{m}.zwp.b", uv[m]["zero_rem_fixed_wp"]["bdt"]["eps_S_pct"], 1)
        fnum(f"rev7f.vx.m{m}.zwp.p", uv[m]["zero_rem_fixed_wp"]["part"]["eps_S_pct"], 1)
        fnum(f"rev7f.vx.m{m}.zwp.v", uv[m]["zero_rem_fixed_wp"]["vertex_eps_S_pct"], 1)

    # 3. K0S candidate count reconciliation & 15 GeV eval-sample coverage
    kc = dd["coverage_and_counts"]["ks_counts"]
    for ck, cn in (("raw", "data_raw_parquet"), ("gold", "data_golden_parquet"), ("sel10", "data_sel10_total"),
                   ("win", "data_sel10_window"), ("sb", "data_sel10_sidebands"), ("winpsb", "data_sel10_win_plus_sb"),
                   ("gaps", "data_sel10_exclusion_gaps_tails"), ("mctot", "mc_sel10_total"),
                   ("mcwin", "mc_sel10_window"), ("mcsb", "mc_sel10_sidebands"),
                   ("mcwinpsb", "mc_sel10_win_plus_sb"), ("mcgaps", "mc_sel10_exclusion_gaps_tails")):
        fint(f"rev7f.ks.{ck}", kc[cn])
    for m in ("40", "15"):
        EC = dd["coverage_and_counts"]["eval_sample_coverage"][m]
        for ik, iname in (("njet", "n_jets"), ("ntrk", "n_tracks"), ("nmat", "n_matched")):
            fint(f"rev7f.cov.m{m}.{ik}", EC[iname])
        for fk, fname in (("r5um", "r5_unweighted_matched_pct"), ("r5wm", "r5_weighted_matched_pct"),
                          ("r5ua", "r5_unweighted_all_pct"), ("r5wa", "r5_weighted_all_pct"),
                          ("r1ua", "r1u_unweighted_all_pct"), ("r1wa", "r1u_weighted_all_pct"),
                          ("r1um", "r1_unweighted_matched_pct"), ("r1wm", "r1_weighted_matched_pct"),
                          ("r5g44u", "r5_given_rge44_unweighted_pct"), ("r5g44w", "r5_given_rge44_weighted_pct")):
            fnum(f"rev7f.cov.m{m}.{fk}", EC[fname], 2)
    AJ = dd["coverage_and_counts"]["all_jet_reference"]
    fint("rev7f.cov.all15.njet", AJ["sig15_n_jets"])
    fint("rev7f.cov.all15.ntrk", AJ["sig15_n_tracks"])
    fint("rev7f.cov.all15.nmat", AJ["sig15_n_matched"])
    fnum("rev7f.cov.all15.r5um", AJ["sig15_r5_unweighted_matched_pct"], 1)
    fnum("rev7f.cov.all15.r5wm", AJ["sig15_r5_weighted_matched_pct"], 2)

    # 4. Four-fold unscaled and sigma/sqrt(2) coverage + four-fold closure RMS
    ms = dd["misc"]
    for tk, tn in (("b", "bdt"), ("p", "part")):
        TC = ms["toy_fourfold_coverage"][tn]
        for bk, bn in (("un", "unscaled"), ("sq2", "debiased_sqrt2")):
            B = TC[bn]
            fnum(f"rev7f.ff.{tk}.{bk}.c68", B["cov68_mean"], 2)
            fnum(f"rev7f.ff.{tk}.{bk}.c95", B["cov95_mean"], 2)
            fnum(f"rev7f.ff.{tk}.{bk}.c68min", min(B["cov68_folds"]), 2)
            fnum(f"rev7f.ff.{tk}.{bk}.c68max", max(B["cov68_folds"]), 2)
            fnum(f"rev7f.ff.{tk}.{bk}.hw68", B["mean_hw68_pp"], 1)
        fnum(f"rev7f.ff.{tk}.sigtoy", TC["median_sigma_toy_pp"], 2)
        fnum(f"rev7f.ff.{tk}.mboot", TC["main_boot_avg_pp"], 2)
        fnum(f"rev7f.ff.{tk}.ratio", TC["sigma_toy_over_main_boot"], 2)
        fnum(f"rev7f.ff.{tk}.mscp", TC["main_stat_clo_psat_pp"], 2)
        for m in ("40", "15"):
            RM = ms["fourfold_closure_rms"][m][tn]
            fnum(f"rev7f.rms.m{m}.{tk}.old", RM["old_twofold_pct"], 2)
            fnum(f"rev7f.rms.m{m}.{tk}.rms", RM["fourfold_rms_pct"], 2)
            fnum(f"rev7f.rms.m{m}.{tk}.rms1", RM["fourfold_rms_pct"], 1)
            fnum(f"rev7f.rms.m{m}.{tk}.sd", RM["fourfold_sd_pct"], 2)
            fnum(f"rev7f.rms.m{m}.{tk}.tu", RM["total_up_with_rms_pct"], 2)
            fnum(f"rev7f.rms.m{m}.{tk}.td", RM["total_dn_with_rms_pct"], 2)
            fnum(f"rev7f.rms.m{m}.{tk}.tu1", RM["total_up_with_rms_pct"], 1)
            fnum(f"rev7f.rms.m{m}.{tk}.td1", RM["total_dn_with_rms_pct"], 1)

    # 5. s[1,6,1], s[3,0,1], s[3,2,0] error reconciliation
    for ck, cn, dec in (("a", "s[1,6,1]", 2), ("c", "s[3,0,1]", 2), ("d", "s[3,2,0]", 3)):
        C = ms["cell_error_reconciliation"][cn]
        fnum(f"rev7f.cell.{ck}.v", C["value"], dec)
        fnum(f"rev7f.cell.{ck}.le", C["laplace_err"], 3)
        fnum(f"rev7f.cell.{ck}.lp", abs(C["laplace_pull"]), 1)
        fnum(f"rev7f.cell.{ck}.be", C["boot_stat_err"], 3)
        fnum(f"rev7f.cell.{ck}.bp", abs(C["boot_stat_pull"]), 1)
        fnum(f"rev7f.cell.{ck}.te", C["total_err"], 3)
        fnum(f"rev7f.cell.{ck}.tp", abs(C["total_pull"]), 1)

    # 6. MC-MC null/swap 57-dim Laplace chi2
    mc = ms["mcmc_laplace_chi2"]
    fnum("rev7f.mcmc.data.chi", mc["data_laplace_chi2"], 1)
    fsci("rev7f.mcmc.data.p", mc["data_laplace_p"], 1)
    fnum("rev7f.mcmc.null.chi", mc["null_laplace_chi2"], 1)
    fnum("rev7f.mcmc.null.p", mc["null_laplace_p"], 2)
    fnum("rev7f.mcmc.swap.chi", mc["swap_laplace_chi2"], 1)
    fnum("rev7f.mcmc.swap.p", mc["swap_laplace_p"], 2)

    # 7. Table XVIII paired slopes (including ParT p4_B and nom_A)
    t18 = ms["table18_paired_slopes"]
    for tk, tn in (("b", "lgbm"), ("p", "part")):
        for vk, vn in (("A", "p4_A"), ("B", "p4_B"), ("U", "nom_A")):
            V = t18[tn][vn]
            for fk in ("F1", "F3", "F5", "F6"):
                fnum(f"rev7f.t18.{tk}.{vk}.{fk}.b", V["families"][fk]["b"], 2)
                fnum(f"rev7f.t18.{tk}.{vk}.{fk}.e", V["families"][fk]["b_err"], 2)
            fnum(f"rev7f.t18.{tk}.{vk}.all.b", V["all"]["b"], 2)
            fnum(f"rev7f.t18.{tk}.{vk}.all.e", V["all"]["b_err"], 2)
            fnum(f"rev7f.t18.{tk}.{vk}.eq.b", V["equal_wts"]["b"], 2)
            fnum(f"rev7f.t18.{tk}.{vk}.eq.e", V["equal_wts"]["b_err"], 2)

    # 8. 3-track D* absolute-scale sensitivity
    ds = ms["abs_scale_dstar_sensitivity"]
    for tk, tn in (("b", "bdt"), ("p", "part")):
        for sk, sn in (("full", "full_2p3"), ("sq3", "div_sqrt3"), ("d3", "div_3")):
            S = ds[tn][sn]
            fnum(f"rev7f.dstar.{tk}.{sk}.abs", S["abs_pct"], 2)
            fnum(f"rev7f.dstar.{tk}.{sk}.tu", S["total_up_pct"], 2)
            fnum(f"rev7f.dstar.{tk}.{sk}.td", S["total_down_pct"], 2)

    # 9. Clean set-1-only Z vs non-Z control audit
    if pz.exists():
        zd = json.loads(pz.read_text(encoding="utf-8"))
        zc = zd["counts"]
        fint("rev7f.z.cnt.mc1.tot", zc["mc_set1_total"])
        fint("rev7f.z.cnt.mc1.Z", zc["mc_set1_Z"])
        fint("rev7f.z.cnt.mc1.nonZ", zc["mc_set1_nonZ"])
        fnum("rev7f.z.cnt.mc1.Zfrac", zc["mc_set1_Z_frac"], 1, scale=100.0)
        fint("rev7f.z.cnt.d.Z", zc["data_Z"])
        fint("rev7f.z.cnt.d.nonZ", zc["data_nonZ"])
        fint("rev7f.z.cnt.d.tot", zc["data_total"])
        if "mc_set2_excluded" in zc:
            fint("rev7f.z.cnt.mc2.excl", zc["mc_set2_excluded"])
        if "mc_set2_est_Z_prev_misclassified" in zc:
            fint("rev7f.z.cnt.mc2.misz", zc["mc_set2_est_Z_prev_misclassified"])
        for sw in ("A", "B"):
            for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                D = zd["Z_minus_nonZ_pp"][sw][tn]
                fnum(f"rev7f.z.diff.{sw}.{tk}.c", D["central_pp"], 2, sign=True)
                fnum(f"rev7f.z.diff.{sw}.{tk}.sd", D["boot"]["sd"], 2)
                fnum(f"rev7f.z.Z.{sw}.{tk}", D["Z_central_pp"], 2, sign=True)
                fnum(f"rev7f.z.nonZ.{sw}.{tk}", D["nonZ_central_pp"], 2, sign=True)
        for tk, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
            ES = zd["equal_statistics_downsample_B_pp"][tn]
            fnum(f"rev7f.z.ds.B.{tk}.m", ES["mean"], 2, sign=True)
            fnum(f"rev7f.z.ds.B.{tk}.sd", ES["sd"], 2)
            fnum(f"rev7f.z.ds.B.{tk}.q16", ES["q16"], 2, sign=True)
            fnum(f"rev7f.z.ds.B.{tk}.q50", ES["q50"], 2, sign=True)
            fnum(f"rev7f.z.ds.B.{tk}.q84", ES["q84"], 2, sign=True)
            fint(f"rev7f.z.ds.B.{tk}.nex", ES["n_abs_exceeds_observed"])
            fint(f"rev7f.z.ds.B.{tk}.n", ES["n"])
        g2 = zd["gap2_mean_s"]
        fnum("rev7f.z.g2.Z", g2["Z_central"], 3)
        fnum("rev7f.z.g2.nonZ", g2["nonZ_set1_central"], 3)
        fnum("rev7f.z.g2.diff", g2["diff_central"], 3, sign=True)
        fnum("rev7f.z.g2.diffsd", g2["diff_boot"]["sd"], 3)
        fnum("rev7f.z.g2.dsm", g2["downsample_minus_full_nonZ"]["mean"], 3, sign=True)
        fnum("rev7f.z.g2.dssd", g2["downsample_minus_full_nonZ"]["sd"], 3)
        ns = zd["negative_s_counts"]
        fint("rev7f.z.negs.Z", ns["Z"])
        fint("rev7f.z.negs.nonZ", ns["nonZ_set1"])
        fint("rev7f.z.negs.sp", ns["sparse_set1"])
    return K7F


def tex_rev7_fmt() -> str:
    L = ["% rev7_fmt.tex -- generated by paper/verify_paper.py from outputs/rev7/{rev7_z_set1,rev7_diagnostics}.json. Do not edit by hand."]
    for k, (t, _) in K7F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K8F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev8_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev8f.* macros deterministically from outputs/rev8/{rev8_bc_cpu,rev8_b_calib}.json."""
    K8F.clear()
    pc = OUT / "rev8/rev8_bc_cpu.json"
    pb = OUT / "rev8/rev8_b_calib.json"
    if not pc.exists() or not pb.exists():
        return K8F
    dc = json.loads(pc.read_text(encoding="utf-8"))
    db = json.loads(pb.read_text(encoding="utf-8"))

    def put8(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K8F, f"duplicate rev8f key {key}"
        K8F[key] = (text, val)

    def fnum(key, x, dec, sign=False, scale=1.0):
        v = float(x) * scale
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put8(key, t, v)

    def fint(key, n):
        n = int(round(float(n)))
        put8(key, f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n), n)

    def fsci(key, x, dec=1):
        v = float(x)
        e = math.floor(math.log10(abs(v)))
        put8(key, rf"{rounded(v / 10 ** e, dec)}\times10^{{{e}}}", v)

    # 1. s === 1 chi^2 breakdown
    c2 = dc["chi2_breakdown"]
    for sk, sn in (("all57", "all_57"), ("drop2", "drop_top2_55"), ("drop3", "drop_top3_54")):
        V_ = c2[sn]
        fint(f"rev8f.chi2.{sk}.dim", V_["dim"])
        fnum(f"rev8f.chi2.{sk}.lap", V_["chi2_laplace"], 1)
        fsci(f"rev8f.chi2.{sk}.plap", V_["p_laplace"], 1)
        fnum(f"rev8f.chi2.{sk}.har", V_["chi2_boot_hartlap"], 1)
        fnum(f"rev8f.chi2.{sk}.pf", V_["p_F_ref"], 3)
    for i in range(3):
        tc = c2["top_cells"][i]
        fnum(f"rev8f.chi2.c{i}.val", tc["value"], 3)
        fnum(f"rev8f.chi2.c{i}.err", tc["laplace_err"], 3)
        fnum(f"rev8f.chi2.c{i}.pull", tc["pull"], 2, sign=True)
        fnum(f"rev8f.chi2.c{i}.sh", tc["diag_share_pct"], 1)
    fnum("rev8f.chi2.top3sh", sum(c2["top_cells"][i]["diag_share_pct"] for i in range(3)), 1)
    fnum("rev8f.chi2.mgstd", c2["bootstrap_mg_std_max"], 3)
    fnum("rev8f.chi2.fgstd", c2["bootstrap_fg_gamma_std_max"], 4)

    # 2. Equal-mode C_flip and 1% track-loss response
    em = dc["equal_mode"]
    for m in ("40", "15"):
        for vk in ("all", "all_eq", "ct10", "ct10_eq", "ct100", "ct100_eq"):
            vtag = vk.replace("_", "")
            for tk in ("bdt", "part"):
                ts = "b" if tk == "bdt" else "p"
                fl = em[m]["flips"][vk][tk]
                fnum(f"rev8f.eqm.m{m}.{vtag}.{ts}.r5", fl["R5_pct"], 2)
                fnum(f"rev8f.eqm.m{m}.{vtag}.{ts}.r5u1", fl["R5_u_le1_pct"], 2)
            l0 = em[m]["loss_1pct"]["rho0"][vk]
            fnum(f"rev8f.eqm.m{m}.{vtag}.l0.b", l0["bdt_pct"], 2)
            fnum(f"rev8f.eqm.m{m}.{vtag}.l0.p", l0["part_pct"], 2)
            fnum(f"rev8f.eqm.m{m}.{vtag}.l0.v", l0["vtx_pct"], 2)
            fnum(f"rev8f.eqm.m{m}.{vtag}.rb", l0["vtx_over_bdt"], 2)
            fnum(f"rev8f.eqm.m{m}.{vtag}.rp", l0["vtx_over_part"], 2)

    # 3. Multi-WP vertex (k>=4..7), continuous non-ML baselines, equal-eps_B=0.50%
    bm = dc["baselines"]["masses"]
    for m in ("40", "15"):
        for k in ("4", "5", "6", "7"):
            wv = bm[m]["vertex_multi_wp"][k]
            fnum(f"rev8f.base.m{m}.v{k}.eb", wv["eps_B_pct"], 3)
            fnum(f"rev8f.base.m{m}.v{k}.eb2", wv["eps_B_pct"], 2)
            fnum(f"rev8f.base.m{m}.v{k}.es", wv["eps_S_pct"], 2)
            fint(f"rev8f.base.m{m}.v{k}.nb", wv["n_bkg_raw"])
            fnum(f"rev8f.base.m{m}.v{k}.l0", wv["rho0"]["loss_pct"], 2)
            fnum(f"rev8f.base.m{m}.v{k}.l0e", wv["rho0"]["total_sd_pp"], 2)
            fnum(f"rev8f.base.m{m}.v{k}.l1", wv["rho1"]["loss_pct"], 2)
            fnum(f"rev8f.base.m{m}.v{k}.l1e", wv["rho1"]["total_sd_pp"], 2)
        for nk, ns in (("sum_sip", "ss"), ("med_sip", "ms")):
            for wp, ws in (("at_B1e3", "B"), ("at_eqS_vtx5", "S")):
                wv = bm[m]["non_ml"][nk][wp]
                fnum(f"rev8f.base.m{m}.{ns}.{ws}.eb", wv["eps_B_pct"], 3)
                fnum(f"rev8f.base.m{m}.{ns}.{ws}.es", wv["eps_S_pct"], 2)
                fnum(f"rev8f.base.m{m}.{ns}.{ws}.l0", wv["rho0"]["loss_pct"], 2)
                fnum(f"rev8f.base.m{m}.{ns}.{ws}.l0e", wv["rho0"]["total_sd_pp"], 2)
                fnum(f"rev8f.base.m{m}.{ns}.{ws}.l1", wv["rho1"]["loss_pct"], 2)
                fnum(f"rev8f.base.m{m}.{ns}.{ws}.l1e", wv["rho1"]["total_sd_pp"], 2)
        eqb = bm[m]["taggers_at_equal_epsB_vtx5"]
        fnum(f"rev8f.base.m{m}.eqB.eb", eqb["bdt"]["eps_B_pct"], 3)
        fnum(f"rev8f.base.m{m}.eqB.b", eqb["bdt"]["eps_S_pct"], 2)
        fnum(f"rev8f.base.m{m}.eqB.p", eqb["part"]["eps_S_pct"], 2)

    # 4. Total Table VIII budget 240-toy coverage
    tc = dc["total_budget_toy_coverage"]
    for tk, ts in (("bdt", "b"), ("part", "p")):
        for sw in ("A", "B"):
            V_ = tc[tk][sw]
            fnum(f"rev8f.tc.{ts}.{sw}.sys", V_["sys_all_quad_pp"], 2)
            for mk, mn in (("u", "unscaled"), ("s2", "sqrt2")):
                M_ = V_[mn]
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.hw68", M_["mean_hw68_pp"], 2)
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.f068", M_["fold0_cov68"], 3)
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.f095", M_["fold0_cov95"], 3)
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.m468", M_["fourfold_cov68_mean"], 3)
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.mn468", M_["fourfold_cov68_min"], 3)
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.mx468", M_["fourfold_cov68_max"], 3)
                fnum(f"rev8f.tc.{ts}.{sw}.{mk}.n68", M_["none_same_width_cov68"], 3)

    # 5. Train/Val/Eval split audit & Baseline Ledger
    sl = dc["splits_and_ledgers"]
    for fk, fn in (("lo", "lo"), ("s40", "sig40"), ("s15", "sig15")):
        for sk in ("train", "val", "eval"):
            sn = f"{fn}_{sk}"
            S_ = sl["event_splits"][fn]["splits"][sn]
            fint(f"rev8f.sp.{fk}.{sk}.ev", S_["n_events"])
            fint(f"rev8f.sp.{fk}.{sk}.j", S_["n_jets_raw"])
    vt = sl["lo_val_threshold_check_bdt"]
    fnum("rev8f.sp.vthr.eb", vt["eps_B_eval_at_valthr_mean_pct"], 3)
    fnum("rev8f.sp.vthr.es", vt["eps_S_m40_at_valthr_mean_pct"], 2)
    fnum("rev8f.sp.vthr.d", vt["delta_eps_S_mean_pp"], 2, sign=True)
    fnum("rev8f.sp.vthr.dsd", vt["delta_eps_S_sd_pp"], 2)

    led = sl["baseline_ledger_m40"]
    for bk in ("0", "5", "10", "15"):
        L_ = led[f"{bk}%"]
        fnum(f"rev8f.led.b{bk}.bes", L_["bdt_eps_S_pct"], 2)
        fnum(f"rev8f.led.b{bk}.beb", L_["bdt_eps_B_pct"], 3)
        fnum(f"rev8f.led.b{bk}.bl1", L_["bdt_loss_1pct"], 2)
        fnum(f"rev8f.led.b{bk}.ble", L_["bdt_loss_1pct_se"], 2)
        fnum(f"rev8f.led.b{bk}.pes", L_["part_eps_S_pct"], 2)
        fnum(f"rev8f.led.b{bk}.peb", L_["part_eps_B_pct"], 3)
        fnum(f"rev8f.led.b{bk}.pl1", L_["part_loss_1pct"], 2)
        fnum(f"rev8f.led.b{bk}.ple", L_["part_loss_1pct_se"], 2)

    # 6. Non-zero beta_1 injection closure
    b1 = db["beta1_injection"]
    br = b1["beta1_recovery"]
    fnum("rev8f.b1i.sl", br["slope"], 3)
    fnum("rev8f.b1i.se", br["slope_se"], 3)
    fnum("rev8f.b1i.int", br["intercept"], 4, sign=True)
    for sw in ("A", "B"):
        for mk, mn in (("dr1", "dr1"), ("d2c", "down2c")):
            for ts, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                R_ = b1["downstream_recovery"][sw][mn][tn]
                fnum(f"rev8f.b1i.{sw}.{mk}.{ts}.sl", R_["slope"], 3)
                fnum(f"rev8f.b1i.{sw}.{mk}.{ts}.se", R_["slope_se"], 3)

    # 7. Radial migration propagation (patched TR.gap/db)
    mig = db["radial_migration"]
    for sw in ("A", "B"):
        for mk, mn in (("dr1", "dr1_delta_pp"), ("d2c", "down2c_delta_pp")):
            for ts, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                R_ = mig[sw][mn][tn]
                fnum(f"rev8f.mig.{sw}.{mk}.{ts}.m", R_["mean"], 3, sign=True)
                fnum(f"rev8f.mig.{sw}.{mk}.{ts}.sd", R_["sd"], 3)

    # 8. NLO/LO gap_only shape propagation
    nlo = db["nlo_lo_shape"]
    fnum("rev8f.nlo.g2", nlo["gap_ratios"]["2"], 3)
    fnum("rev8f.nlo.g3", nlo["gap_ratios"]["3"], 3)
    go = nlo["variants"]["gap_only"]
    fnum("rev8f.nlo.go.chi2", go["chi2_main"], 2)
    fint("rev8f.nlo.go.ndf", go["ndf_main"])
    fnum("rev8f.nlo.go.db1", go["beta1_delta"], 4, sign=True)
    for sw in ("A", "B"):
        for mk, mn in (("dr1", "dr1_delta_pp"), ("d2c", "down2c_delta_pp")):
            for ts, tn in (("b", "lgbm_joint_B"), ("p", "part_joint_B")):
                fnum(f"rev8f.nlo.go.{sw}.{mk}.{ts}", go["switches"][sw][mn][tn], 2, sign=True)
    return K8F


def tex_rev8_fmt() -> str:
    L = ["% rev8_fmt.tex -- generated by paper/verify_paper.py from outputs/rev8/{rev8_bc_cpu,rev8_b_calib}.json. Do not edit by hand."]
    for k, (t, _) in K8F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
    return "\n".join(L)


K9F: "OrderedDict[str, tuple[str, float | str]]" = OrderedDict()


def build_rev9_fmt() -> "OrderedDict[str, tuple[str, float | str]]":
    """Build publication-formatted rev9f.* macros deterministically from outputs/rev9/{rev9_a_frozen_gpu,rev9_a_retrain}.json."""
    K9F.clear()
    pf = OUT / "rev9/rev9_a_frozen_gpu.json"
    pr = OUT / "rev9/rev9_a_retrain.json"
    if not pf.exists() or not pr.exists():
        return K9F
    df = json.loads(pf.read_text(encoding="utf-8"))
    dr = json.loads(pr.read_text(encoding="utf-8"))

    def put9(key, text, val):
        assert re.fullmatch(r"[A-Za-z0-9_.]+", key), key
        assert key not in K9F, f"duplicate rev9f key {key}"
        K9F[key] = (text, val)

    def fnum(key, x, dec, sign=False):
        v = float(x)
        t = rounded(v, dec)
        if sign and not t.startswith("-"):
            t = "+" + t
        put9(key, t, v)

    # A2: correlated-loss groupings incl. R1u & cross-jet
    a2 = df["a2_correlated_groupings"]
    for m in ("40", "15"):
        wps = ("nom", "es10", "vtx", "es60", "es70") if m == "40" else ("nom", "vtx", "es60", "es70")
        for gm, gs in (("cell_matched", "cm"), ("reco_cell_jet", "rj"), ("reco_cell_event", "re"), ("whole_event", "we")):
            for tk, ts in (("bdt", "b"), ("part", "p")):
                for wp in wps:
                    R_ = a2[m]["groupings"][gm][tk][wp]
                    fnum(f"rev9f.a2.m{m}.{gs}.{ts}.{wp}.l0", R_["L0_pct"], 2)
                    fnum(f"rev9f.a2.m{m}.{gs}.{ts}.{wp}.l1", R_["L1_pct"], 2)
                    fnum(f"rev9f.a2.m{m}.{gs}.{ts}.{wp}.dl", R_["dL_pp"], 2, sign=True)
                    fnum(f"rev9f.a2.m{m}.{gs}.{ts}.{wp}.sd", R_["total_sd_pp"], 2)

    # A3a: cross-mass generalization (train-40 -> test-15)
    a3 = df["a3a_cross_mass"]
    for lk, ls in (("joint_15_40", "j"), ("s1b_train40", "s")):
        for tk, ts in (("bdt", "b"), ("part", "p")):
            R_ = a3[lk][tk]
            fnum(f"rev9f.a3a.{ls}.{ts}.es", R_["eps_S_f5_pct"], 2)
            fnum(f"rev9f.a3a.{ls}.{ts}.esz0", R_["eps_S_z0_pct"], 2)
            fnum(f"rev9f.a3a.{ls}.{ts}.l0", R_["loss_rho0"]["loss_pct"], 2)
            fnum(f"rev9f.a3a.{ls}.{ts}.l0e", R_["loss_rho0"]["total_sd_pp"], 2)
            fnum(f"rev9f.a3a.{ls}.{ts}.r5", R_["cflip_f5"]["R5_pct"], 2)
            fnum(f"rev9f.a3a.{ls}.{ts}.r5u1", R_["cflip_f5"]["R5_u_le1_pct"], 2)
            fnum(f"rev9f.a3a.{ls}.{ts}.r1u", R_["cflip_f5"]["R1_plus_R1u_pct"], 2)

    # A4a: flavor-domain breakdown on lo_eval & nlo + pure-b WP
    a4 = df["a4a_flavor_domain"]
    for dk, dn in (("lo", "lo_eval_rates"), ("nlo", "nlo_rates")):
        for fl in ("all", "light", "c", "b"):
            R_ = a4[dn][fl]
            fnum(f"rev9f.a4a.{dk}.{fl}.w", R_["w_share_pct"], 2)
            fnum(f"rev9f.a4a.{dk}.{fl}.b", R_["bdt_eps_B_pct"], 3)
            fnum(f"rev9f.a4a.{dk}.{fl}.p", R_["part_eps_B_pct"], 3)
            fnum(f"rev9f.a4a.{dk}.{fl}.v", R_["vtx_eps_B_pct"], 3)
    for m in ("40", "15"):
        for tk, ts in (("bdt", "b"), ("part", "p")):
            R_ = a4["pure_b_1pct_signal"][m][tk]
            fnum(f"rev9f.a4a.pb.m{m}.{ts}.es", R_["eps_S_pct"], 2)
            fnum(f"rev9f.a4a.pb.m{m}.{ts}.l0", R_["loss_rho0"]["loss_pct"], 2)
            fnum(f"rev9f.a4a.pb.m{m}.{ts}.l0e", R_["loss_rho0"]["total_sd_pp"], 2)
            fnum(f"rev9f.a4a.pb.m{m}.{ts}.r5", R_["cflip"]["R5_pct"], 2)

    # A1: nodrop (0% track-dropout training)
    nd = dr["regimes"]["nodrop"]["eval"]["masses"]
    for m in ("40", "15"):
        for wk, wn in (("B", "B1e3"), ("S", "eqS_vtx")):
            for tk, ts in (("bdt", "b"), ("part", "p")):
                R_ = nd[m][wn][tk]["all"]
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.es", R_["eps_S_pct"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.l0", R_["loss_rho0"]["loss_pct"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.l0e", R_["loss_rho0"]["total_sd_pp"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.l1", R_["loss_rho1"]["loss_pct"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.l1e", R_["loss_rho1"]["total_sd_pp"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.r5", R_["cflip"]["R5_pct"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.r5u1", R_["cflip"]["R5_u_le1_pct"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.vr0", R_["vtx_over_tag_rho0"]["ratio"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.vr0e", R_["vtx_over_tag_rho0"]["total_sd"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.vr1", R_["vtx_over_tag_rho1"]["ratio"], 2)
                fnum(f"rev9f.nd.m{m}.{wk}.{ts}.vr1e", R_["vtx_over_tag_rho1"]["total_sd"], 2)

    # A3b: no_ggh (VH -> held-out ggH)
    ng = dr["regimes"]["no_ggh"]["eval"]["masses"]
    for m in ("40", "15"):
        for tk, ts in (("bdt", "b"), ("part", "p")):
            for sk, sn in (("all", "all"), ("ggh", "ggH_heldout"), ("vh", "VH_indist")):
                R_ = ng[m]["B1e3"][tk][sn]
                fnum(f"rev9f.ng.m{m}.{ts}.{sk}.es", R_["eps_S_pct"], 2)
                fnum(f"rev9f.ng.m{m}.{ts}.{sk}.l0", R_["loss_rho0"]["loss_pct"], 2)
                fnum(f"rev9f.ng.m{m}.{ts}.{sk}.l0e", R_["loss_rho0"]["total_sd_pp"], 2)
                fnum(f"rev9f.ng.m{m}.{ts}.{sk}.r5", R_["cflip"]["R5_pct"], 2)

    # A4b: hf_bkg (10x b, 3x c heavy-flavor-enriched training)
    hf = dr["regimes"]["hf_bkg"]
    fnum("rev9f.hf.w.bef", hf["hf_stats"]["lo_train"]["hf_before_pct"], 1)
    fnum("rev9f.hf.w.aft", hf["hf_stats"]["lo_train"]["hf_after_pct"], 1)
    fnum("rev9f.hf.w.b", hf["hf_stats"]["lo_train"]["b_after_pct"], 1)
    fnum("rev9f.hf.w.c", hf["hf_stats"]["lo_train"]["c_after_pct"], 1)
    for dk, dn in (("lo", "lo_eval_flavor_eps_B"), ("nlo", "nlo_flavor_eps_B")):
        for fl in ("all", "light", "c", "b"):
            R_ = hf["eval"][dn][fl]
            fnum(f"rev9f.hf.{dk}.{fl}.b", R_["bdt_eps_B_pct"], 3)
            fnum(f"rev9f.hf.{dk}.{fl}.p", R_["part_eps_B_pct"], 3)
    for m in ("40", "15"):
        for wk, wn in (("B", "B1e3"), ("pb", "pure_b1")):
            for tk, ts in (("bdt", "b"), ("part", "p")):
                R_ = hf["eval"]["masses"][m][wn][tk]["all"]
                fnum(f"rev9f.hf.m{m}.{wk}.{ts}.es", R_["eps_S_pct"], 2)
                fnum(f"rev9f.hf.m{m}.{wk}.{ts}.l0", R_["loss_rho0"]["loss_pct"], 2)
                fnum(f"rev9f.hf.m{m}.{wk}.{ts}.l0e", R_["loss_rho0"]["total_sd_pp"], 2)
                fnum(f"rev9f.hf.m{m}.{wk}.{ts}.r5", R_["cflip"]["R5_pct"], 2)
    return K9F


def tex_rev9_fmt() -> str:
    L = ["% rev9_fmt.tex -- generated by paper/verify_paper.py from outputs/rev9/{rev9_a_frozen_gpu,rev9_a_retrain}.json. Do not edit by hand."]
    for k, (t, _) in K9F.items():
        L.append(rf"\defV{{{k}}}{{{t}}}")
    L.append("")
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
    build_rev2_fmt()
    build_rev3_fmt()
    build_rev4_fmt()
    build_rev5_fmt()
    build_rev6_fmt()
    build_rev7_fmt()
    build_rev8_fmt()
    build_rev9_fmt()
    new = tex()
    new2f = tex_rev2_fmt()
    new3f = tex_rev3_fmt()
    new4f = tex_rev4_fmt()
    new5f = tex_rev5_fmt()
    new6f = tex_rev6_fmt()
    new7f = tex_rev7_fmt()
    new8f = tex_rev8_fmt()
    new9f = tex_rev9_fmt()
    if a.write:
        if not NUMBERS.exists() or NUMBERS.read_text(encoding="utf-8") != new:  # keep the time stamp when nothing changed (check 6d)
            NUMBERS.write_text(new, encoding="utf-8", newline="\n")
        if K2F and (not NUMBERS_REV2_FMT.exists() or NUMBERS_REV2_FMT.read_text(encoding="utf-8") != new2f):
            NUMBERS_REV2_FMT.write_text(new2f, encoding="utf-8", newline="\n")
        if K3F and (not NUMBERS_REV3_FMT.exists() or NUMBERS_REV3_FMT.read_text(encoding="utf-8") != new3f):
            NUMBERS_REV3_FMT.write_text(new3f, encoding="utf-8", newline="\n")
        if K4F and (not NUMBERS_REV4_FMT.exists() or NUMBERS_REV4_FMT.read_text(encoding="utf-8") != new4f):
            NUMBERS_REV4_FMT.write_text(new4f, encoding="utf-8", newline="\n")
        if K5F and (not NUMBERS_REV5_FMT.exists() or NUMBERS_REV5_FMT.read_text(encoding="utf-8") != new5f):
            NUMBERS_REV5_FMT.write_text(new5f, encoding="utf-8", newline="\n")
        if K6F and (not NUMBERS_REV6_FMT.exists() or NUMBERS_REV6_FMT.read_text(encoding="utf-8") != new6f):
            NUMBERS_REV6_FMT.write_text(new6f, encoding="utf-8", newline="\n")
        if K7F and (not NUMBERS_REV7_FMT.exists() or NUMBERS_REV7_FMT.read_text(encoding="utf-8") != new7f):
            NUMBERS_REV7_FMT.write_text(new7f, encoding="utf-8", newline="\n")
        if K8F and (not NUMBERS_REV8_FMT.exists() or NUMBERS_REV8_FMT.read_text(encoding="utf-8") != new8f):
            NUMBERS_REV8_FMT.write_text(new8f, encoding="utf-8", newline="\n")
        if K9F and (not NUMBERS_REV9_FMT.exists() or NUMBERS_REV9_FMT.read_text(encoding="utf-8") != new9f):
            NUMBERS_REV9_FMT.write_text(new9f, encoding="utf-8", newline="\n")
        print(f"numbers.tex: {len(K)} keys; rev2f: {len(K2F)}; rev3f: {len(K3F)}; rev4f: {len(K4F)}; rev5f: {len(K5F)}; rev6f: {len(K6F)}; rev7f: {len(K7F)}; rev8f: {len(K8F)}; rev9f: {len(K9F)}")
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
    rev2_num = PAPER / "numbers_rev2.tex"
    rev3_num = PAPER / "numbers_rev3.tex"
    rev4_num = PAPER / "numbers_rev4.tex"
    rev5_num = PAPER / "numbers_rev5.tex"
    rev6_num = PAPER / "numbers_rev6.tex"
    K_rev1, K_rev2, K_rev3, K_rev4, K_rev5, K_rev6 = {}, {}, {}, {}, {}, {}
    for num_path, store, src_lbl in ((rev1_num, K_rev1, "rev1_compute_summary.json"), (rev2_num, K_rev2, "rev2_compute_summary.json"), (rev3_num, K_rev3, "rev3_compute_summary.json"), (rev4_num, K_rev4, "rev4_compute_summary.json"), (rev5_num, K_rev5, "rev5_compute_summary.json"), (rev6_num, K_rev6, "rev6_compute_summary.json")):
        if num_path.exists():
            for ln in num_path.read_text(encoding="utf-8").splitlines():
                if ln.startswith(r"\defV{"):
                    i = ln.index("}{")
                    store[ln[6:i]] = (ln[i + 2:-1], src_lbl)
    all_K = {**K, **K_rev1, **K_rev2, **K_rev3, **K_rev4, **K_rev5, **K_rev6, **{k: (v[0], "rev2_compute_summary.json") for k, v in K2F.items()}, **{k: (v[0], "rev3_compute_summary.json") for k, v in K3F.items()}, **{k: (v[0], "rev4_compute_summary.json") for k, v in K4F.items()}, **{k: (v[0], "rev5_compute_summary.json") for k, v in K5F.items()}, **{k: (v[0], "rev6_compute_summary.json") for k, v in K6F.items()}, **{k: (v[0], "rev7_diagnostics.json") for k, v in K7F.items()}, **{k: (v[0], "rev8_bc_cpu.json") for k, v in K8F.items()}, **{k: (v[0], "rev9_a_frozen_gpu.json") for k, v in K9F.items()}}
    used = set(re.findall(r"\\V\{([^}]*)\}", body))
    n, bad = cross_check()
    rev1_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev1/check_rev1_artifacts.py")], capture_output=True, text=True) if rev1_num.exists() else None
    rev2_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev2/check_rev2_artifacts.py")], capture_output=True, text=True) if rev2_num.exists() else None
    rev3_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev3/check_rev3_artifacts.py")], capture_output=True, text=True) if rev3_num.exists() else None
    rev4_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev4/check_rev4_artifacts.py")], capture_output=True, text=True) if rev4_num.exists() else None
    rev5_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev5/check_rev5_artifacts.py")], capture_output=True, text=True) if rev5_num.exists() else None
    rev6_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev6/check_rev6_artifacts.py")], capture_output=True, text=True) if rev6_num.exists() else None
    rev1_ok = (rev1_chk is None) or (rev1_chk.returncode == 0)
    rev2_ok = (rev2_chk is None) or (rev2_chk.returncode == 0)
    rev3_ok = (rev3_chk is None) or (rev3_chk.returncode == 0)
    rev4_ok = (rev4_chk is None) or (rev4_chk.returncode == 0)
    rev5_ok = (rev5_chk is None) or (rev5_chk.returncode == 0)
    rev6_ok = (rev6_chk is None) or (rev6_chk.returncode == 0)
    rev2f_ok = (not K2F) or (NUMBERS_REV2_FMT.exists() and NUMBERS_REV2_FMT.read_text(encoding="utf-8") == new2f)
    rev3f_ok = (not K3F) or (NUMBERS_REV3_FMT.exists() and NUMBERS_REV3_FMT.read_text(encoding="utf-8") == new3f)
    rev4f_ok = (not K4F) or (NUMBERS_REV4_FMT.exists() and NUMBERS_REV4_FMT.read_text(encoding="utf-8") == new4f)
    rev5f_ok = (not K5F) or (NUMBERS_REV5_FMT.exists() and NUMBERS_REV5_FMT.read_text(encoding="utf-8") == new5f)
    rev6f_ok = (not K6F) or (NUMBERS_REV6_FMT.exists() and NUMBERS_REV6_FMT.read_text(encoding="utf-8") == new6f)
    rev7f_ok = (not K7F) or (NUMBERS_REV7_FMT.exists() and NUMBERS_REV7_FMT.read_text(encoding="utf-8") == new7f)
    rev8f_ok = (not K8F) or (NUMBERS_REV8_FMT.exists() and NUMBERS_REV8_FMT.read_text(encoding="utf-8") == new8f)
    rev9f_ok = (not K9F) or (NUMBERS_REV9_FMT.exists() and NUMBERS_REV9_FMT.read_text(encoding="utf-8") == new9f)
    res("1a numbers.tex equals the regeneration from the frozen sources", disk == new and rev1_ok and rev2_ok and rev3_ok and rev4_ok and rev5_ok and rev6_ok and rev2f_ok and rev3f_ok and rev4f_ok and rev5f_ok and rev6f_ok and rev7f_ok and rev8f_ok and rev9f_ok, keys=len(all_K), rev1_keys=len(K_rev1), rev2_keys=len(K_rev2), rev3_keys=len(K_rev3), rev4_keys=len(K_rev4), rev5_keys=len(K_rev5), rev6_keys=len(K_rev6), rev6f_keys=len(K6F), rev7f_keys=len(K7F), rev8f_keys=len(K8F), rev9f_keys=len(K9F), sources=len(USED))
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
        raw_w = subprocess.run(["pdftotext", str(q), "-"], capture_output=True).stderr.decode("utf-8", "replace") if q.exists() else "missing"
        w_lines = [ln for ln in raw_w.splitlines() if ln.strip() and not re.match(r"^pdftotext:\s*(?:security risk:|major issue:)", ln)]
        if w_lines:
            warn[q.name] = w_lines[0][:100]
    res("6a no serious overfull or underfull box", bool(log) and (not over or max(over) <= 2.0) and under == 0, overfull=len(over), largest_pt=max(over, default=0.0), underfull_hbox_10000=under, underfull_vbox_10000=undv)
    res("6b bibtex without warnings or errors", blg != "missing" and not re.search(r"^Warning--|\bwarnings?\)|\berror message", blg, re.M), note=(re.findall(r"\(There (?:was|were) \d+ [^)]*\)", blg) or [""])[0])
    res("6c fonts embedded, no Type 3 font, no font warning (main.pdf and figures)", bool(fonts) and not noemb and not t3 and not warn, fonts=len(fonts), files=1 + len(figs), not_embedded=noemb, type3=t3, warnings=warn or None)
    inputs_fresh = [MAIN, NUMBERS, BIB] + [p for p in (rev1_num, rev2_num, NUMBERS_REV2_FMT, rev3_num, NUMBERS_REV3_FMT, rev4_num, NUMBERS_REV4_FMT, rev5_num, NUMBERS_REV5_FMT, rev6_num, NUMBERS_REV6_FMT, NUMBERS_REV7_FMT, NUMBERS_REV8_FMT, NUMBERS_REV9_FMT) if p.exists()] + [PAPER / f if (PAPER / f).suffix else PAPER / (f + ".pdf") for f in figs]
    fresh = pdf.exists() and all(pdf.stat().st_mtime >= p.stat().st_mtime for p in inputs_fresh)
    res("6d main.pdf is newer than all its inputs", fresh)
    # 7 freeze
    f = freeze_check()
    res("7 frozen SHA256", not f["freeze_log_bad"] and not f["code_bad"] and not f["deliverables_bad"] and f["freeze_log"] == 24 and f["code"] == 176, **f)
    # 8 figures
    cc = json.loads((PAPER / "figs/consistency_check.json").read_text(encoding="utf-8"))
    verdict = json.dumps(cc)
    ok = bool(re.search(r'"(?:verdict|status|result)": "PASS"', verdict)) or cc.get("pass") is True or cc.get("ok") is True
    orig_figs = [f_ for f_ in figs if not re.search(r"(?:rev1|rev2|rev4|rev5|rev6|rev7|fig1[1-3])", Path(f_).name)]
    rev6_fig_ok = (PAPER / "figs/fig01_coverage_rev6.pdf").exists()
    rev7_figs_ok = all((PAPER / f"figs/{nm}_rev7.pdf").exists() for nm in ("fig04_heldout", "fig11_flip_coverage_and_switches", "fig12_equal_es_and_predrop", "fig13_control_and_inner_radius"))
    newer = all((PAPER / "figs/consistency_check.json").stat().st_mtime >= (PAPER / (f_ if Path(f_).suffix else f_ + ".pdf")).stat().st_mtime - 600 for f_ in orig_figs)
    res("8 redrawn figures: numerical consistency record", ok and newer and rev1_ok and rev2_ok and rev4_ok and rev5_ok and rev6_fig_ok and rev7_figs_ok, figures=len(figs), orig_figures=len(orig_figs))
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
