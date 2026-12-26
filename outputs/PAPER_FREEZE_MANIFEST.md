# DEVIANT Paper Freeze 清单

生成：2026-12-21 16:39，脚本 `scripts/stage2c/make_freeze_manifest.py`。取消单个文件的只读属性：`attrib -R <文件>`。
状态：外部终审为**有条件 Go**，5 处必改与 3 项复现已完成；实验代码、标定接口和规则全部冻结。之后只写论文，不再改实验代码。

## 1. 头条（Data/MC 信号效率比 − 1，ε_B = 10⁻³，基线 0.85，有界 4 GeV，开关 A）

| 样本 | 标注器 | 中心值 % | 自助法 16–84% | 总不确定度 % | 开关 B 并列（中心 / 总） | 无界压力测试 |
|---|---|---|---|---|---|---|
| m_S = 40 GeV | LightGBM | **+0.18** | +2.12 / −1.83 | **+7.68 / −7.60** | −1.48，+4.5 / −4.5 | +4.56，+11.3 / −11.2 |
| m_S = 40 GeV | ParT | **−0.21** | +1.91 / −1.57 | **+7.14 / −7.05** | −1.25，+4.3 / −4.4 | +4.12，+10.2 / −10.3 |
| m_S = 15 GeV | LightGBM | **+0.20** | +2.89 / −2.99 | **+10.40 / −10.43** | −1.11，+5.6 / −6.1 | +6.04，+15.7 / −15.9 |
| m_S = 15 GeV | ParT | **−0.63** | +2.27 / −3.13 | **+9.42 / −9.66** | −1.90，+6.6 / −6.9 | +4.71，+15.0 / −15.2 |

m40 预算项（LightGBM / ParT，%）：产额方法（冻结，保守上限） 5.03 / 4.64；绝对径迹效率 ±2.3% 3.24 / 3.18；饱和点 3–8 GeV 3.03 / 3.07；闭合 |b| 2.92 / 2.35；损失相关性 ρ 0.65 / 0.69；额外径迹 0.60 / 0.35；局部密度 0.33 / 0.26；近距离对 0.04 / 0.02。

## 2. 标定、玩具与事后诊断

| 量 | 数值 |
|---|---|
| β₁（有界，拟合 / 边带产额） | 0.039 ± 0.037 / 0.127 ± 0.036 |
| 边带等向性拟合 | χ²/ndf = 164.6 / 58（p = 4e-12），由 3 个 z ≥ 0.9 格主导 |
| 去掉 3 格（仅诊断，不进头条） | β₁ 0.0414 / 0.0375；m40 LightGBM 方法差 1.4%（只替换 β₁）或 0.2%（主拟合一致重做），总包络约 ±6.0% 或 ±5.8% |
| T5 覆盖率 68 / 95%（LightGBM，240 玩具） | 有界 A 统计 0.64 / 0.967；完整 0.79 / 0.996；不标定同半宽 0.96 / 1.000 |
| 同一完整区间，换用四折各自的公共偏移 | 68%：0.79 / 0.86 / 0.54 / 0.66（平均 0.71）；95%：1.00 / 1.00 / 0.96 / 0.97（平均 0.98） |
| 去公共偏移、σ_toy/√2 的统计区间 | 0.68 / 0.95 |
| 配对响应斜率（76 对，LightGBM / ParT） | 有界 A 0.84 ± 0.08 / 0.81 ± 0.07；六族等权 0.71 ± 0.09 / 0.71 ± 0.09；有界 B 0.46 ± 0.04 / 0.50 ± 0.04；无界 2.19 ± 0.22 / 2.15 ± 0.21 |
| 配对响应误差 \|·\| 68 / 95%，RMS（有界 A） | LightGBM 1.1 / 4.0%，1.75%；ParT 1.1 / 3.6%，1.59% |
| 四折闭合（m40 LightGBM，有界 A） | −4.72 / −3.49 / +5.53 / +4.14%，均值 +0.37 ± 2.6%；β₁ −0.071 / −0.041 / +0.086 / +0.071，均值 +0.011 |
| m40 径迹 p_T ≥ 4 / 8 GeV | r ≥ 4.4 cm 匹配径迹 47.5 / 21.0%；全部径迹 30.4 / 12.4% |

## 3. 终稿图与交付文件

| 文件（`outputs/paper_figs_v3/`） | 内容 | SHA256（pdf / png，前 16 位） |
|---|---|---|
| `fig1a_calibration_sf_map.{pdf,png}` | K_S0 标定 SF 图、斜率、模板选择、饱和扫描 | `fdcc72d6d3c5ab48` / `250329135ad40afd` |
| `fig1b_extrapolation_closure.{pdf,png}` | 留出任务、pull RMS、对称 MC–MC 闭合 | `2ffe2797be6d6d07` / `88948ebfb659062f` |
| `fig2_3d_coverage.{pdf,png}` | (r, d0, p_T) 三维覆盖 | `a1ac6d2d41698138` / `e48940b5849d7b57` |
| `fig3_tagger_shift_budget.{pdf,png}` | 径迹损失灵敏度、区域拆分、效率比预算 | `07c4c471056b7614` / `a3f5e13ea4f0cbca` |
| `fig4_toy_coverage_benchmark.{pdf,png}` | T5 玩具覆盖率、配对响应、包络与信号统计量 | `22b51a5dd23397df` / `1443671e11186fe3` |

| 交付文件 | SHA256 |
|---|---|
| `outputs/stage2/stage2c_report.md` | `39276b6f401f973995eda164f30a43586eb469195635b121315b55d2aa086533` |
| `outputs/stage2/stage2c_summary.json` | `b91d23a4004351048a1ad60e59ecd6335f0073931559c2e73ff422e2794625d0` |
| `outputs/paper_figs_v3/captions.md` | `e32c7d2922137ee6aac5422f6f48d7dcffb623e50e3b06eb0423c174f191fec5` |
| `outputs/stage2c/paired_null.json` | `656eda3ef72bc787bf694f355d1a70dae6d4dbe259e6732eccb3c9ba1c7d9bfa` |
| `outputs/stage2c/fourfold_closure.json` | `24d6e9cd88ecd63f83ae2b20928668ec6d9da435013198cd9073784470c3274a` |
| `outputs/stage2c/method_diag_z09.json` | `9bd56249def95dea29f91fd39bc6e578d8bc3194778832ab2425f2868d091482` |
| `outputs/stage2c/freeze_facts.json` | `05dff6e7542e760822539abfee5ad37f3a27a3b4533e8bab8f4bf9ecd9c19eff` |

## 4. 冻结记录

`configs/freeze_log.json` 共 24 条，全部重新计算 SHA256，24 条一致，0 条不一致。单元测试：126 个，失败 0，错误 0，跳过 0。

| 冻结文件 | 冻结时间 | SHA256 |
|---|---|---|
| `configs/ks_cuts_0b.json` | 2026-12-15 21:51:14 | `f8d43b4b3da040187956abd9dfe233817a166081e10da29c2769aace65c49670` |
| `configs/manifests/gate0_closure.json` | 2026-12-15 23:02:32 | `1387b0e88053825da113d2503d91b0db7c9559b87e73821232d8f81bd7b56103` |
| `configs/pu_reweight_rule.json` | 2026-12-15 23:15:23 | `f735e480d68cb1709d50a5aa96bb348a005c3482c7c100f830042b3e81ae24b7` |
| `configs/closure_rules.json` | 2026-12-15 23:15:23 | `28da8fec27c1e39709c4b2481cbf74264ff01b91c6e2ff2abe59764533cd3bc1` |
| `configs/layouts/pat_Electron_v38.json` | 2026-12-15 23:15:23 | `8d507ff4d29eea7a5c63868ddd20c7b3562a6d584c3b8033d0547cfb659fbe70` |
| `data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt` | 2026-12-16 10:54:17 | `e63961f7d175746c3d1ba985d293de0a822d041094c7991c41cffa661d982e28` |
| `configs/pu_reweight_rule_stage1.json` | 2026-12-16 10:54:17 | `2897c1fa0df6ac06568c680240916e8ebb01eae0aa56a1bcb8772a4189378926` |
| `configs/pu_table_stage1_lo.json` | 2026-12-16 10:54:18 | `fe239f8b090365c26c3562b3f752daa868260d3b19fc5bb664fc4b27262ece66` |
| `configs/stage1a_rules.json` | 2026-12-16 10:59:54 | `f6cb466aa050f1bf055e818a9b6a9e53021c8a971ec8d39d59777a503af4b10f` |
| `outputs/stage1/calibration_interface.npz` | 2026-12-16 15:55:23 | `15af5ecdab0c3ea4a559a004a3cc18f7a0652eaf964a7c2ccf6b0efd6b80b701` |
| `outputs/stage1/calibration_interface.json` | 2026-12-16 15:55:23 | `62459722657f5cfc6630ab11af725d46cd7ce9f4ef94c07dc87864b1a2c461df` |
| `configs/stage1b_rules.json` | 2026-12-16 16:15:25 | `75cf3ae85f9f961f61280bcc664118b5b29e8e1b0183abb9fef2fc543e73e513` |
| `configs/stage2a_rules.json` | 2026-12-16 20:57:05 | `0cf69a3b94a655cd4d52e1592cc0257e28cad94e1188cca2d9e4889325a8711d` |
| `outputs/stage2/calibration_interface_v2.npz` | 2026-12-16 23:28:19 | `f3b52bc97d443c85758bfd2257f0280db6190be6a71d8c601cb13e7064e98476` |
| `outputs/stage2/calibration_interface_v2.json` | 2026-12-16 23:28:19 | `57911f51526edb90a7d84970f16769a88d13f04efdd78c81932ee7a9d0f8c7cb` |
| `configs/stage2a_v2p1_rules.json` | 2026-12-17 07:12:59 | `124e889a1c3bc5be4b38a3d8b0089c81b9d62001abb51cff4817039baf2c9133` |
| `outputs/stage2/calibration_interface_v2p1.npz` | 2026-12-17 11:23:16 | `d18bbb2679278f3afaa119b84eca43697a61f0a9b67a19270dce416744584a6e` |
| `outputs/stage2/calibration_interface_v2p1.json` | 2026-12-17 11:23:16 | `039df1ab846530253fa8983955207108cea29cd647291ed0998d14c8f4ea0201` |
| `configs/stage2b_rules.json` | 2026-12-17 11:42:33 | `85610dde706d335ae96b38a2edb6c2f36fa50212fc40b2be7a26ec375860f537` |
| `configs/manifests/stage2c_dy_ks_extra.json` | 2026-12-17 15:50:36 | `0b210cf12956074c73d48f015ac5cc767d11d7748e036294dadee98100593be6` |
| `configs/stage2c_rules.json` | 2026-12-17 15:56:56 | `930bc34a878b82fad971ea60ba33ccd18b5592c10a6b8d4a84171786a14b6bde` |
| `outputs/stage2/calibration_interface_v2p2.npz` | 2026-12-19 01:52:12 | `4b31f60c6cd4d34d8dd5445071fc0df618a0a851dc5c8e85683086b5e4763eea` |
| `outputs/stage2/calibration_interface_v2p2.json` | 2026-12-19 01:52:12 | `b26638ece47eca4fbdde5fdf287315cdc4da0b87909b4f04cb4c73532a192b09` |
| `configs/manifests/paper_freeze_code.json` | 2026-12-21 16:39:14 | `c8c8997362d68271769945295b15313943a5644d6cff2b06667b35ef7d58dacc` |

实验代码：`configs/manifests/paper_freeze_code.json` 列出 176 个文件的 SHA256（scripts/、src/、tests/ 与其余 configs），这些文件已设为只读。

## 5. 复现命令（在 `E:\DEVIANT` 下按顺序执行）

`run_chain2c.py` 遇到 `logs/stage2c/chain_*.done` 标记会跳过对应阶段。要从零重跑，请在项目副本中删除这些标记和对应输出，不要在本目录覆盖冻结文件。更早阶段的脚本见各阶段报告。

```powershell
python scripts/stage2c/run_ks_skim.py --procs 6 --streams 8 --budget 16      # 流式读取 180 个新文件（需联网）
python scripts/stage2c/run_chain2c.py                                        # 标定、接口、预算、玩具、出图、汇总
python scripts/stage2c/paired_null2c.py --calib --procs 8                    # 76 个零注入标定，约 1 h
python scripts/stage2c/fourfold_closure.py --calib --ds --procs 4            # 四折闭合
python scripts/stage2c/method_diag2c.py --calib --ds                         # z ≥ 0.9 三格诊断
python scripts/stage2c/freeze_facts2c.py
python scripts/stage2c/paired_null2c.py --ds
python scripts/stage2c/paired_null2c.py --analyse
python scripts/stage2c/make_fig4_v3.py
python scripts/stage2c/assemble2c.py
python -m pytest tests -q
python scripts/stage2c/make_freeze_manifest.py --check                       # 只核对 SHA256
```

T5 的 2160 个玩具标定在 Mac mini（ARM64）上完成（`scripts/stage2c/run_mac_toys.sh`）；配对分析两侧都用 x86 结果。两个平台的 β₁ 差为 0.10σ（RMS），不会逐位相同。
