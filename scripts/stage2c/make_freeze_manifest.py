"""Paper Freeze: check every frozen SHA256, freeze the experiment code, and write outputs/PAPER_FREEZE_MANIFEST.md.
--check   verify every configs/freeze_log.json entry (and the code list, once frozen); exit code 1 on any mismatch
--lock    hash all experiment code (scripts/, src/, tests/) and the other configs into configs/manifests/paper_freeze_code.json, add that
          list to the freeze log and set the listed files read-only (undo one file with: attrib -R <file>); refuses to run twice with
          different content
--write   write the manifest from the final JSON products (the test counts come from logs/stage2c/freeze_tests/*.xml)
python scripts/stage2c/make_freeze_manifest.py --check --lock --write"""
from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import frozen as FZ   # noqa: E402

CODE = ROOT / "configs" / "manifests" / "paper_freeze_code.json"
DST = ROOT / "outputs" / "PAPER_FREEZE_MANIFEST.md"
O2, FIG = ROOT / "outputs" / "stage2c", ROOT / "outputs" / "paper_figs_v3"
FIGS = [("fig1a_calibration_sf_map", "K_S0 标定 SF 图、斜率、模板选择、饱和扫描"), ("fig1b_extrapolation_closure", "留出任务、pull RMS、对称 MC–MC 闭合"),
        ("fig2_3d_coverage", "(r, d0, p_T) 三维覆盖"), ("fig3_tagger_shift_budget", "径迹损失灵敏度、区域拆分、效率比预算"),
        ("fig4_toy_coverage_benchmark", "T5 玩具覆盖率、配对响应、包络与信号统计量")]
DELIV = ["outputs/stage2/stage2c_report.md", "outputs/stage2/stage2c_summary.json", "outputs/paper_figs_v3/captions.md",
         "outputs/stage2c/paired_null.json", "outputs/stage2c/fourfold_closure.json", "outputs/stage2c/method_diag_z09.json", "outputs/stage2c/freeze_facts.json"]
rd = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))   # noqa: E731


def code_files():
    fs = [p for d in ("scripts", "src", "tests") for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix in (".py", ".sh", ".json", ".toml")
          and "__pycache__" not in p.parts]
    logged = {e["file"] for e in rd(FZ.LOG)["entries"]}
    fs += [p for p in (ROOT / "configs").rglob("*") if p.is_file() and p not in (FZ.LOG, CODE) and p.relative_to(ROOT).as_posix() not in logged]
    return sorted(fs)


def check():
    E = rd(FZ.LOG)["entries"]
    bad = [e["file"] for e in E if not (ROOT / e["file"]).exists() or FZ.sha256(ROOT / e["file"]) != e["sha256"]]
    print(f"freeze log: {len(E)} entries, {len(E) - len(bad)} match, mismatches {bad}")
    if CODE.exists():
        C = rd(CODE)["files"]
        b2 = [f for f, v in C.items() if not (ROOT / f).exists() or FZ.sha256(ROOT / f) != v["sha256"]]
        print(f"code list: {len(C)} files, {len(C) - len(b2)} match, mismatches {b2}")
        bad += b2
    return E, bad


def lock():
    fs = {p.relative_to(ROOT).as_posix(): dict(sha256=FZ.sha256(p), bytes=p.stat().st_size) for p in code_files()}
    if CODE.exists():
        assert rd(CODE)["files"] == fs, "the frozen code list exists and differs from the working tree"
    else:
        CODE.write_text(json.dumps(dict(name="DEVIANT Paper Freeze: experiment code and configs", created=time.strftime("%Y-%m-%d %H:%M:%S"),
                                        note="files already in configs/freeze_log.json are not repeated here", files=fs), indent=1), encoding="utf-8")
    FZ.freeze(CODE, "Paper Freeze: SHA256 list of all experiment code (scripts/, src/, tests/) and remaining configs; no experiment code changes after this point")
    for f in fs:
        FZ.make_read_only(ROOT / f)
    print(f"locked {len(fs)} files; {CODE.relative_to(ROOT)}")


def tests():
    n = dict(tests=0, failures=0, errors=0, skipped=0)
    for x in sorted((ROOT / "logs" / "stage2c" / "freeze_tests").glob("*.xml")):
        for s in ET.parse(x).getroot().iter("testsuite"):
            for k in n:
                n[k] += int(s.get(k, 0))
    return n


def write():
    p1 = lambda x: f"{100 * x:+.1f}".replace("-", "−")   # noqa: E731
    p2 = lambda x: f"{100 * x:+.2f}".replace("-", "−")   # noqa: E731
    B = {(m, v): rd(O2 / f"budget_m{m}_{v}.json") for m in (40, 15) for v in ("p4", "nom")}
    PN, F4, MD, FF, TS = (rd(O2 / f"{k}.json") for k in ("paired_null", "fourfold_closure", "method_diag_z09", "freeze_facts", "toys_summary"))
    Q = (("LightGBM", "lgbm_joint_B", "lgbm"), ("ParT", "part_joint_B", "part"))
    L = ["# DEVIANT Paper Freeze 清单", "", f"生成：{time.strftime('%Y-%m-%d %H:%M')}，脚本 `scripts/stage2c/make_freeze_manifest.py`。取消单个文件的只读属性：`attrib -R <文件>`。",
         "状态：外部终审为**有条件 Go**，5 处必改与 3 项复现已完成；实验代码、标定接口和规则全部冻结。之后只写论文，不再改实验代码。", "",
         "## 1. 头条（Data/MC 信号效率比 − 1，ε_B = 10⁻³，基线 0.85，有界 4 GeV，开关 A）", "",
         "| 样本 | 标注器 | 中心值 % | 自助法 16–84% | 总不确定度 % | 开关 B 并列（中心 / 总） | 无界压力测试 |", "|---|---|---|---|---|---|---|"]
    for m in (40, 15):
        for lab, q, _ in Q:
            a, b, u = (B[(m, v)]["totals"][k]["all"][q] for v, k in (("p4", "A_0.85"), ("p4", "B_0.85"), ("nom", "A_0.85")))
            L.append(f"| m_S = {m} GeV | {lab} | **{p2(a['central'])}** | {p2(a['boot_up'])} / {p2(-a['boot_down'])} | **{p2(a['total_up'])} / {p2(-a['total_down'])}** | "
                     f"{p2(b['central'])}，{p1(b['total_up'])} / {p1(-b['total_down'])} | {p2(u['central'])}，{p1(u['total_up'])} / {p1(-u['total_down'])} |")
    it = B[(40, "p4")]["items"]["A_0.85"]
    names = dict(sideband_shift="产额方法（冻结，保守上限）", abs_scale="绝对径迹效率 ±2.3%", saturation_envelope="饱和点 3–8 GeV", closure_bias="闭合 |b|", rho_envelope="损失相关性 ρ",
                 extra_tracks="额外径迹", sparse_density="局部密度", close_pair="近距离对")
    L += ["", "m40 预算项（LightGBM / ParT，%）：" + "；".join(f"{n} {100 * it[k]['all'][Q[0][1]]:.2f} / {100 * it[k]['all'][Q[1][1]]:.2f}" for k, n in names.items()) + "。", "",
          "## 2. 标定、玩具与事后诊断", "", "| 量 | 数值 |", "|---|---|"]
    f = MD["isotropy_fits"]
    T = TS["budgets"]["all_lgbm_joint_B"]
    cv = lambda k: f"{T[k]['coverage68']['value']:.2f} / {T[k]['coverage95']['value']:.3f}"   # noqa: E731
    r = {t: PN["taggers"][t]["cases"] for t in ("lgbm", "part")}
    pm = lambda d: f"{d['b']:.2f} ± {d['b_err']:.2f}"   # noqa: E731
    cm = r["lgbm"]["p4_A"]["coverage_common_mode"]
    db = r["lgbm"]["p4_A"]["coverage_debiased"]["all240_sigma_over_sqrt2"]
    e = {t: r[t]["p4_A"]["response_error"] for t in r}
    fo = F4["downstream"]["m40_lgbm_p4_A"]["all"]
    fb = F4["slopes"]["p4"]["beta1"]
    md = {t: MD["downstream_m40"][f"{t}_A"] for t in ("lgbm", "part")}
    L += [f"| β₁（有界，拟合 / 边带产额） | {f['fit_all']['beta1']:.3f} ± {f['fit_all']['beta1_err']:.3f} / {f['sideband_all']['beta1']:.3f} ± {f['sideband_all']['beta1_err']:.3f} |",
          f"| 边带等向性拟合 | χ²/ndf = {f['sideband_all']['chi2']:.1f} / {f['sideband_all']['ndf']}（p = {f['sideband_all']['p']:.0e}），由 3 个 z ≥ 0.9 格主导 |",
          f"| 去掉 3 格（仅诊断，不进头条） | β₁ {f['fit_zlt09']['beta1']:.4f} / {f['sideband_zlt09']['beta1']:.4f}；m40 LightGBM 方法差 {100 * abs(md['lgbm']['item_zlt09_beta1_substitution']):.1f}%（只替换 β₁）或 {100 * md['lgbm']['item_zlt09']:.1f}%（主拟合一致重做），总包络约 ±{100 * max(md['lgbm']['total_zlt09_beta1_substitution']):.1f}% 或 ±{100 * max(md['lgbm']['total_zlt09']):.1f}% |",
          f"| T5 覆盖率 68 / 95%（LightGBM，240 玩具） | 有界 A 统计 {cv('ii_bounded_A_stat')}；完整 {cv('ii_bounded_A_full')}；不标定同半宽 {cv('i_none_same_sigma')} |",
          f"| 同一完整区间，换用四折各自的公共偏移 | 68%：{' / '.join(format(x['c68']['frac'], '.2f') for x in cm['folds'])}（平均 {cm['mean_full68']:.2f}）；95%：{' / '.join(format(x['c95']['frac'], '.2f') for x in cm['folds'])}（平均 {cm['mean_full95']:.2f}） |",
          f"| 去公共偏移、σ_toy/√2 的统计区间 | {db['c68']['frac']:.2f} / {db['c95']['frac']:.2f} |",
          f"| 配对响应斜率（76 对，LightGBM / ParT） | 有界 A {pm(r['lgbm']['p4_A']['slope_paired'])} / {pm(r['part']['p4_A']['slope_paired'])}；六族等权 {pm(r['lgbm']['p4_A']['slope_paired_equal_family'])} / {pm(r['part']['p4_A']['slope_paired_equal_family'])}；"
          f"有界 B {pm(r['lgbm']['p4_B']['slope_paired'])} / {pm(r['part']['p4_B']['slope_paired'])}；无界 {pm(r['lgbm']['nom_A']['slope_paired'])} / {pm(r['part']['nom_A']['slope_paired'])} |",
          f"| 配对响应误差 \\|·\\| 68 / 95%，RMS（有界 A） | LightGBM {e['lgbm']['abs_q68']:.1f} / {e['lgbm']['abs_q95']:.1f}%，{e['lgbm']['rms']:.2f}%；ParT {e['part']['abs_q68']:.1f} / {e['part']['abs_q95']:.1f}%，{e['part']['rms']:.2f}% |",
          f"| 四折闭合（m40 LightGBM，有界 A） | {' / '.join(p2(x) for x in fo['folds'])}%，均值 {p2(fo['mean'])} ± {100 * fo['mean_err_approx']:.1f}%；β₁ {' / '.join(format(x, '+.3f').replace('-', '−') for x in fb['folds'])}，均值 {fb['mean']:+.3f} |",
          f"| m40 径迹 p_T ≥ 4 / 8 GeV | r ≥ 4.4 cm 匹配径迹 {100 * FF['tracks']['m40']['displaced_pt_ge4']:.1f} / {100 * FF['tracks']['m40']['displaced_pt_ge8']:.1f}%；全部径迹 {100 * FF['tracks']['m40']['all_pt_ge4']:.1f} / {100 * FF['tracks']['m40']['all_pt_ge8']:.1f}% |",
          "", "## 3. 终稿图与交付文件", "", "| 文件（`outputs/paper_figs_v3/`） | 内容 | SHA256（pdf / png，前 16 位） |", "|---|---|---|"]
    for n, d in FIGS:
        L.append(f"| `{n}.{{pdf,png}}` | {d} | `{FZ.sha256(FIG / f'{n}.pdf')[:16]}` / `{FZ.sha256(FIG / f'{n}.png')[:16]}` |")
    L += ["", "| 交付文件 | SHA256 |", "|---|---|"] + [f"| `{p}` | `{FZ.sha256(ROOT / p)}` |" for p in DELIV]
    E, bad = check()
    n = tests()
    L += ["", "## 4. 冻结记录", "", f"`configs/freeze_log.json` 共 {len(E)} 条，全部重新计算 SHA256，{len(E) - len(bad)} 条一致，{len(bad)} 条不一致。"
          f"单元测试：{n['tests']} 个，失败 {n['failures']}，错误 {n['errors']}，跳过 {n['skipped']}。", "", "| 冻结文件 | 冻结时间 | SHA256 |", "|---|---|---|"]
    L += [f"| `{x['file']}` | {x['frozen_at']} | `{x['sha256']}` |" for x in E]
    if CODE.exists():
        L += ["", f"实验代码：`{CODE.relative_to(ROOT).as_posix()}` 列出 {len(rd(CODE)['files'])} 个文件的 SHA256（scripts/、src/、tests/ 与其余 configs），这些文件已设为只读。"]
    L += ["", "## 5. 复现命令（在 `E:\\DEVIANT` 下按顺序执行）", "",
          "`run_chain2c.py` 遇到 `logs/stage2c/chain_*.done` 标记会跳过对应阶段。要从零重跑，请在项目副本中删除这些标记和对应输出，不要在本目录覆盖冻结文件。更早阶段的脚本见各阶段报告。", "", "```powershell",
          "python scripts/stage2c/run_ks_skim.py --procs 6 --streams 8 --budget 16      # 流式读取 180 个新文件（需联网）",
          "python scripts/stage2c/run_chain2c.py                                        # 标定、接口、预算、玩具、出图、汇总",
          "python scripts/stage2c/paired_null2c.py --calib --procs 8                    # 76 个零注入标定，约 1 h",
          "python scripts/stage2c/fourfold_closure.py --calib --ds --procs 4            # 四折闭合",
          "python scripts/stage2c/method_diag2c.py --calib --ds                         # z ≥ 0.9 三格诊断",
          "python scripts/stage2c/freeze_facts2c.py", "python scripts/stage2c/paired_null2c.py --ds", "python scripts/stage2c/paired_null2c.py --analyse",
          "python scripts/stage2c/make_fig4_v3.py", "python scripts/stage2c/assemble2c.py", "python -m pytest tests -q",
          "python scripts/stage2c/make_freeze_manifest.py --check                       # 只核对 SHA256", "```", "",
          "T5 的 2160 个玩具标定在 Mac mini（ARM64）上完成（`scripts/stage2c/run_mac_toys.sh`）；配对分析两侧都用 x86 结果。两个平台的 β₁ 差为 0.10σ（RMS），不会逐位相同。", ""]
    DST.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {DST} ({DST.stat().st_size / 1e3:.1f} kB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("check", "lock", "write"):
        ap.add_argument(f"--{a}", action="store_true")
    a = ap.parse_args()
    if a.check and check()[1]:
        raise SystemExit(1)
    if a.lock:
        lock()
    if a.write:
        write()
