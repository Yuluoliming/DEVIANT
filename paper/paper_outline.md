# DEVIANT 论文蓝图（Phase 1）

日期：2026-12-22。状态：待审阅。这里只有结构、落位和要点，**不含正文**。

- 数字来源简写：[M] = `PAPER_FREEZE_MANIFEST.md`；[2C]、[2B]、[2A]、[2Av2.1]、[1B]、[1A]、[0A]、[0B]、[CL] = 各阶段报告；[J] = `stage2c_summary.json`；[C] = `captions.md`。
- 引文键见 `references.bib`，贡献措辞与黑名单见 `novelty_audit.md`。
- D1–D30 是必须写进正文的披露点，汇总在第 4 节。

---

## 1. 标题与体裁

### 标题候选

1. **（推荐）** *Testing a K⁰_S-based displaced-track calibration for displaced-jet taggers with CMS Open Data*
   短，说清了做什么、用什么数据；"testing" 不承诺标定成功。
2. *Kinematic coverage and closure of K⁰_S-based track-efficiency corrections for displaced-jet tagging: a study with CMS 2016 Open Data*
   最具体，但偏长。
3. *How well do K⁰_S decays constrain the efficiency of displaced-jet taggers? A study with public full simulation*
   适合短版。

标题里不用 first、novel、precision、robust。

### 体裁

**主稿推荐 PRD 常规论文（REVTeX 4.2，双栏），先投 arXiv**（hep-ex 主类，交叉 hep-ph 和 physics.data-an）。理由：核心内容是标定、闭合和系统误差，需要完整附录；4–8 页放不下必须披露的内容。预计正文约 13 页，附录约 4 页，另加参考文献。

### 作者身份与合规声明

首页脚注和致谢都写明：独立工作，使用 CERN Open Data 门户公开的 CMS 数据，CMS 和 CERN 都不为本工作背书。正文称 "public CMS data"，不写 "CMS measurement"。

---

## 2. 英文摘要骨架

方括号内是来源，正文中删除。

> **[背景]** Searches for displaced jets rely on the simulated efficiency for tracks with large impact parameters. K⁰_S → π⁺π⁻ decays are the usual control sample for this efficiency.
>
> **[问题与数据]** Using public CMS proton–proton data recorded in 2016 at √s = 13 TeV and the corresponding full simulation, we determine which part of a displaced-jet signal is constrained by this control sample, and we propagate the resulting corrections to a gradient-boosted decision tree and a particle transformer.
>
> **[覆盖]** For H → SS → 4b with m_S = 40 (15) GeV, 11.9% (27.8%) of the truth-matched tracks in signal jets lie in (r, |d₀|, p_T) cells populated by K⁰_S legs in data [2A §4.2]. The remaining tracks rely on extrapolation or on assumptions.
>
> **[主结果]** With a p_T dependence that is bounded at 4 GeV, the data-to-simulation ratio of the signal efficiency at a background efficiency of 10⁻³ differs from unity by +0.18 (+7.68/−7.60)% for the decision tree and −0.21 (+7.14/−7.05)% for the transformer at m_S = 40 GeV [M §1]. The ratio is compatible with unity within the calibration envelope. Its small deviation from unity results from cancellations: the individual calibration factors are not compatible with unity (χ² = 242 for 57 factors, full covariance) [2C §3.7].
>
> **[丢径迹]** For independent track losses, the relative efficiency loss of an explicit ≥ 5-track vertex requirement is 2.03 ± 0.07 (1.90 ± 0.07) times that of the decision tree (transformer). The ratios approach unity when losses are correlated within a jet, radial gap and detector cell, and we find no evidence that such correlations amplify the response of the taggers [2C §3.4].
>
> **[检验与局限]** Held-out tests, simulation closure and out-of-model pseudo-experiments test the self-consistency of the procedure. They also show its limits: the calibration brings no improvement in the p_T extrapolation test, and tracks above 4 GeV, 47.5% of the matched tracks at r ≥ 4.4 cm, are covered by an assumption and not by data [2C §2.3, §3.7].
>
> **[收尾]** All inputs are public, and the analysis chain is documented for reuse.

注意：
- 最后一句的 "for reuse" 只有在你决定公开代码后才能写，见第 6 节第 5 条。
- 摘要不出现 5.0% 方法差的事后诊断值，也不出现 T5 覆盖率的单个数字，因为它们离开限定条件会误导读者。

---

## 3. 主稿分节大纲（PRD，REVTeX 4.2）

论文图号按出现顺序重排，**文件名不变**：

| 论文图号 | 文件 | 位置 | 版式 |
|---|---|---|---|
| Fig. 1 | `fig2_3d_coverage` | Sec. III | 跨双栏 |
| Fig. 2 | `fig1a_calibration_sf_map` | Sec. IV | 跨双栏 |
| Fig. 3 | `fig1b_extrapolation_closure` | Sec. V | 跨双栏 |
| Fig. 4 | `fig3_tagger_shift_budget` | Sec. VI 首次引用 (a–c)，Sec. VII 用 (d–f) | 跨双栏 |
| Fig. 5 | `fig4_toy_coverage_benchmark` | Sec. VII D | 跨双栏 |

`captions.md` 里的配置路径、内部阶段名和 "Review history" 不进论文图注。论文图注在 `paper/` 下另写，数字不变。

### Sec. I — Introduction（约 1.25 页）

- 动机：位移喷注搜寻依赖模拟的大碰撞参数径迹效率。CMS 2403.01556 说明这类差异难以评估；2610.42143 说明公开数据中分不清软 V⁰ 缺失的来源。
- 先例，主动写出：ATLAS LRT 的 K_S0 对比，CMS 2201.05578 在 Z→μμ 中的 K_S0，ATLAS 2505.02429 传播到 transformer，2107.06092 比较过相关与不相关删除，2407.20127 的性能与不确定度关系。
- 三个问题：信号有多少落在覆盖内；标定传到两个标注器后剩多大不确定度；损失相关性是否改变结论。
- 贡献三条，用 `novelty_audit.md` 第 1.3、2.4、3.2 节的措辞。
- 披露：D1。

### Sec. II — Public data, simulation, and reconstruction（约 1.75 页）

- A. 数据：DoubleMuon Run2016G、H（记录 30505、30538）的 **30 个文件**，是数据集的一部分；3,327,364 个事例，经 golden JSON（记录 14220）后 3,208,259 个 [1A §2]。不引用积分亮度。
- B. 模拟：LO DY（35670）用于标定模板、标注器本底和阈值；aMC@NLO DY（35668，24 个文件）用于交叉检查；19 个 H→SS→4b 记录，每个记录 1 个文件，共 58,686 个事例 [0A §1]。
- C. 径迹、喷注和可用喷注定义；自编 MiniAOD 读取；真值匹配。
- D. 堆积重加权，按好顶点数 [CL §8]。
- **Table I**：样本、记录号、事例数、用途。完整 DOI 列表放 Appendix A。
- 披露：D2、D3、D4、D5。

### Sec. III — K⁰_S reconstruction and three-dimensional coverage（约 1.75 页）

- A. 无顶点拟合的几何配对；切割先在 DY 模拟上确定，再看数据 [0B §6.1]。把标准 V⁰ 顶点器的效率单列为 g(r)：三个半径间隙的 Data/MC 为 0.9913 ± 0.0030、0.9746 ± 0.0055、0.9796 ± 0.0045 [1A §11]。
- B. 运动学包络 p_T|d₀| ≤ (0.206 + 0.0057 r) r；写明是初等运动学。只看 (r, |d₀|) 时 47.9% / 77.2%，加上 p_T 后 21.8% / 41.5% [0A §6]。
- C. 主口径覆盖率 11.9% / 27.8%；五区拆分。
- **Fig. 1**（`fig2_3d_coverage`）。
- **Table II**：两种口径并列，写清选择与分母。
- 披露：D6、D7。

### Sec. IV — Displaced-track efficiency calibration（约 2.5 页）

- A. 模型：分格因子、|d₀| 与 |η| 形状、ln p_T 斜率、空间图收缩、局部密度。参考区 S ≡ 1（p_T = 2 GeV）。
- B. 有界 p_T 依赖，p_sat = 4 GeV；扫描 3–8 GeV；无界模型只作压力测试。
- C. 结果：β₁ = 0.039 ± 0.037，总误差 0.095；主拟合 χ²/ndf = 76.9/78；582,191 个 K_S0 [2C §2.2, §3]。
- D. 两种产额方法的差别及来源：边带 β₁ = 0.127 ± 0.036，χ²/ndf = 164.6/58。
- E. 绝对尺度 ±2.3%。
- **Fig. 2**（`fig1a_calibration_sf_map`）。
- **Table III**：p_sat 扫描的 β₁、统计误差、方法差、总误差、χ²/ndf。
- 披露：D8–D13。

### Sec. V — Extrapolation tests and closure（约 1.5 页）

- A. 36 个留出任务：内侧 |d₀| 18 个，p_T 9 个，留一间隙 9 个。
- B. 对称 MC–MC 闭合和四折闭合。
- **Fig. 3**（`fig1b_extrapolation_closure`）。
- **Table IV**：三类任务在四种模型下的 pull RMS，附 N_eff。
- 披露：D14、D15、D16。

### Sec. VI — Taggers and their response to track loss（约 2 页）

- A. 两个标注器，都用 3D DOCA 信息。联合训练后的 ε_S（ε_B = 10⁻³，0.95 预丢弃）：LightGBM 54.1 ± 0.4 / 40.5 ± 0.4%，ParT 57.5 ± 0.7 / 44.4 ± 1.2%（m40 / m15）[2B §2]。
- B. 简化的显式 ≥ 5 径迹顶点；给出定义与 ε_S，说明不是 CMS 2402.15804 的复现。
- C. 独立与相关丢失；ρ 的定义；两种分组；负结果。
- D. Z→μμ 喷注中的本底率：对 LO 为 1.14 / 1.11，对 aMC@NLO 为 1.01 / 0.90 [2B §2]，写成生成器依赖。
- **Fig. 4**（`fig3_tagger_shift_budget`）的 (a–c)、(f)。
- **Table V**：上半为名义性能，下半为每 1% 径迹损失的灵敏度与比值。
- 披露：D17、D18、D19、D20。

### Sec. VII — Data-to-simulation efficiency ratio and out-of-model tests（约 2.5 页）

- A. 注入方法与 0.85 预丢弃；基线 0.95 / 0.90 / 0.85 与外推到 1.0。
- B. 头条：两个质量点、两个标注器；按 cτ 和产生模式的拆分。
- C. 预算与斜率开关 A / B、无界压力测试。
- D. 六族、240 个玩具；配对零注入诊断。
- **Fig. 4** 的 (d, e)；**Fig. 5**（`fig4_toy_coverage_benchmark`）。
- **Table VI**：头条表（A、B、无界三列，与 [M §1] 同结构）。
- **Table VII**：m40 预算项；m15 放附录。
- 披露：D21–D28。

### Sec. VIII — Discussion and conclusions（约 1 页）

- 能得出的：效率比与 1 相容，包络约 ±7–8%（m40）；覆盖率有限；相关性不放大标注器响应。
- 不能得出的：不能逐个修正几个百分点的偏差；不能外推到其他信号、其他年份；不能替代合作组标定。
- 怎样可以改进：大 |d₀| 高 p_T 的探针，例如宇宙线 μ（CMS 1411.6977、2110.04809 的做法）；更多模板；公开的位移触发数据。
- 与实际搜寻的关系：CMS 2409.10806 观测 3 个事件，预期 3.34 ± 1.28，那里计数统计占主导 [2C §6]。
- 披露：D29、D30。

### Appendices（约 4 页）

| 附录 | 内容 | 表 |
|---|---|---|
| A | 全部 24 个 CERN Open Data 记录、标题与 DOI；各产生模式的信号喷注数 | 2 张 |
| B | K_S0 选择、g(r) 定义、产额拟合与空间图收缩的细节 | 1 张 |
| C | 3 个 z ≥ 0.9 边带格的诊断：计数、Λ → pπ 占比、去掉后的 β₁ 与总包络（标明 post hoc） | 1 张 |
| D | T5 各族定义、覆盖率、公共偏移替换、配对响应按族拆分 | 2 张 |
| E | 数值平台：2160 个玩具作业在 ARM64 上计算，704 个与 x86 比对；冻结时间线和事后选择清单 | — |
| F | m_S = 15 GeV 的预算与基线扫描 | 1 张 |

---

## 4. 强制披露清单（逐节落位）

写正文时逐条打勾；Phase 2 校验脚本会检查每个编号都在 LaTeX 源码中出现（以注释 `% D7` 标记）。

### 用户指定的要点

| # | 必须写出的内容 | 位置 | 来源 |
|---|---|---|---|
| D21 | 头条 +0.18 (+7.68/−7.60)% 与 −0.21 (+7.14/−7.05)% 的含义是**"与 1 相容 + 标定包络"**，不是"没有偏差" | 摘要、VII B、VIII | [M §1] |
| D22 | 中心接近 0 来自分格与斜率的抵消：57 格对 1 的 χ² = 168（各格误差）/ 242（完整协方差）；β₁ = 0 时为 −1.7% / −1.5% | 摘要、VII B | [2C §3.7] |
| D11 | 方法差 5.0% 是冻结的保守上限，由 3 个 z ≥ 0.9 边带格主导：低边带计数为 0，高边带与 Λ → pπ 相容的占比为 73%（数据）/ 51%（模拟），χ²/ndf = 164.6/58 | IV D、VII C、附录 C | [2C §2.5] |
| D12 | 去掉 3 格后方法差为 1.4%（只替换 β₁）或 0.2%（一致重做），总包络 ±6.0% / ±5.8%；**只作诊断，不进头条、摘要和结论** | 附录 C，IV D 一句话指向 | [2C §2.5] |
| D9 | p_T ≥ 4 GeV 占 r ≥ 4.4 cm 匹配径迹的 47.5%（≥ 8 GeV 为 21.0%；全部径迹为 30.4% / 12.4%），由有界假设 + 3–8 GeV 包络覆盖，不由数据修正 | 摘要、IV B、VII C | [2C §3.7] |
| D14 | p_T 留出任务相对不标定没有增益（pull RMS 1.12 对 1.03） | 摘要、V A | [2C §2.3] |
| D10 | 有界 4 GeV 升为主模型是**外部评审之后**的物理选择，不是预注册 | IV B、附录 E | [2C §6] |
| D23 | A 与 B 是偏差–方差权衡：零注入散布 3.5% 对 1.5%，配对响应 0.84 对 0.46。B 的结果并列：−1.48% ± 4.5%，−1.25%（+4.3/−4.4） | VII C | [2C §3.7]，[M §1] |
| D24 | "响应误差受闭合 ⊕ 饱和覆盖"只对 A 成立（72/76 对，4.2%）。B 只覆盖 55/76 对（1.7%），**不得沿用** | VII D | [2C §4.6] |
| D25 | T5 限定一：240 个玩具共用伪数据和模板；换用四折偏移后 68% 覆盖率在 0.54–0.86 之间，均值 0.71（95% 均值 0.98） | VII D | [2C §4.6] |
| D26 | T5 限定二：玩具区间不含方法差（5.0%）和绝对尺度（3.2%） | VII D | [2C §4.4] |
| D27 | T5 限定三："不标定、同半宽"覆盖 0.96 / 1.00，所以 T5 证明自洽，不证明标定必要 | VII D | [2C §4.2] |
| D28 | 配对响应：有界 A 轻度衰减，0.84 ± 0.08 / 0.81 ± 0.07，六族等权 0.71 ± 0.09（两者相同）；无界放大约 2 倍，2.19 ± 0.22 / 2.15 ± 0.21 | VII D、附录 D | [M §2] |
| D13 | ±2.3% 引自 CMS 1811.10021（D⁰ 四体 / 二体比）；该文没有给出逐径迹或位移径迹的说法，**全相关逐径迹施加是本文的建模选择** | IV E、VII C | [2C §2.4]，[C] |
| D29 | CMS 2409.10806 的 4–14% 是 GNN 建模对**信号产额**的不确定度，只作量级参照 | VII C 或 VIII、Fig. 5 图注 | [2C §6] |
| D20 | T4 额外径迹用孤立 μ 锥（相对孤立度 < 0.25）测得，偏低密度，是**下限**；高纯位移径迹率 Data/MC 为 1.280 ± 0.006 | VI 或 VII C | [2B §5]，[2C §3.5] |
| D19 | 本底模拟只有一套 LO 生成器；aMC@NLO 只在 Z→μμ 中做生成器依赖的交叉检查 | II B、VI D | [2B §2] |
| D30 | 没有检索到公开的 2016 宇宙线 μ 数据集，所以高 p_T、大 \|d₀\| 区域没有独立探针 | VIII | 2026-12-22 门户检索 |
| D8 | 平台：T5 的 2160 个作业在 ARM64 上计算；与 x86 比对的 704 个，Δ_pred 差 0.08–0.10 σ_toy（RMS），β₁ 差 0.10σ | 附录 E；IV A 一句话指向 | [2C §4.5] |

### 本轮补充的要点（不写会被审稿人问到）

| # | 必须写出的内容 | 位置 | 来源 |
|---|---|---|---|
| D1 | K_S0 标定、Z→μμ 中的 K_S0、传播到 transformer、相关删除的比较都有先例，逐一引用 | I | `novelty_audit.md` |
| D2 | 独立工作；CMS 与 CERN 不背书；数据、模拟全部列 DOI。Golden JSON 记录没有 DOI，只列网址 | 首页脚注、II A、致谢、附录 A | 门户记录 |
| D3 | 数据是 30 个文件的子集，不是完整的 2016 数据；信号每个记录 1 个文件 | II A–B | [1A §2]，[0A §1] |
| D4 | 2016 年前期的 APV25 低效（CMS 2111.08757）与本文 G/H 数据的关系；CMS 2201.05578 的 30% 修正针对整个 2016 年 | II A | 文献，见 `novelty_audit.md` 3.3 |
| D5 | 信号由 ggH 主导（8572 / 14731 个 m40 喷注），W±H 在两种 cτ 下不对称；模式等权的结果并列（+0.17% / −0.18%） | II B、VII B、附录 A | [2C §3.1] |
| D6 | 覆盖率分母含 r < 4.4 cm 的径迹（63.6% / 41.0%）；约 44% 的存储径迹没有真值匹配 | III C、Fig. 1 图注 | [2A §4.2] |
| D7 | 包络 21.8% / 41.5% 与占据格 11.9% / 27.8% 的选择不同，不可互换 | III B–C、Table II | [0A §6]，[2A §4.2] |
| D15 | 四折 MC–MC 闭合：−4.72 / −3.49 / +5.53 / +4.14%，均值 +0.37 ± 2.6%；各折共用模板，误差只是近似；不能排除 2–3% 以内的程序偏差 | V B | [2C §2.6] |
| D16 | 内侧和留一间隙任务上，标定明显优于不标定（0.76 对 1.90，0.85 对 2.18），但常数模型也接近（0.81、0.97），所以数据对形状的约束很弱 | V A | [2C §2.3] |
| D17 | 只移动信号效率；阈值固定在模拟的 ε_B = 10⁻³，**本底效率没有标定** | VI A、VII A | [1B §7] |
| D18 | 显式顶点是简化定义、单一工作点，ε_S 为 21.6% / 22.3%；整喷注分组在 ρ = 1 趋于 1 是构造决定的，结论只用格子分组；ε_B 的处理见第 6 节第 1 条 | VI B–C | [J] `t2_multisalt`，[2B §3] |

另外两条事后披露并入附录 E：标注器架构在 Stage 1B 确定，联合训练在 Stage 2B 完成；`stage2c_rules.json` 写于看过此前全部结果之后 [2C §6]。

### 不得出现

过原点斜率 1.02；"响应无衰减"；"区间偏保守"；"nominal 欠覆盖是方法学发现"；ρ* 或 2/(2−ρ) 作主口径；CMS-DP-2018-050；Stage 2B 的旧头条 +8.7%（只在附录 E 的时间线里可以提到它被取代）。

---

## 5. 短版规划（NeurIPS ML4PS）

**做法：** 主稿定稿后裁切，不新增数字；所有数字用主稿的同一组宏。页数上限以当年征稿通知为准，下面按 4 页正文加附录设计。

**核心故事一句话：** 控制样本只覆盖信号的一小部分，但两个标注器对丢径迹的响应比显式顶点弱，且相关性不放大它。

| 短版部分 | 篇幅 | 来自主稿 | 图表 |
|---|---|---|---|
| 1 Introduction | 0.5 页 | I | — |
| 2 Data and K⁰_S coverage | 0.75 页 | II、III | Fig. 1 的 (a)、(d) |
| 3 Calibration in brief | 0.5 页 | IV、V | 一行 β₁ 与留出结果，不放图 |
| 4 Taggers under track loss | 1 页 | VI | Fig. 4 的 (a)；Table V 下半 |
| 5 Efficiency ratio and tests | 0.75 页 | VII | Table VI 的 m40 两行；Fig. 5 的 (c) |
| 6 Limitations | 0.5 页 | VIII | — |
| 附录 | 不限 | IV–VII | Table VII、T5 三条限定、数据 DOI |

**短版也不能省的披露：** D2、D6、D9、D14、D17、D18、D21、D22、D25–D27，以及 D11 的一句话版本。

**先后与重复发表：** ML4PS 通常不算正式发表，但仍需在投稿时查当年规则，并在主稿致谢中说明短版的存在。单独的面板需要从冻结数据重新排版，见第 6 节第 2 条。

---

## 6. Phase 2 开始前需要你决定的事

1. **显式顶点的 ε_B。** 冻结产物里没有。建议批准一次只读评估，用冻结的顶点定义和现有 LO 检验份，不改任何结果。不批准就在 Sec. VI 写明没有给出，并把 2.03 / 1.90 的表述限定为"相对灵敏度"。
2. **图的字号。** 5 张终稿图原宽 15.8–21.7 英寸，图中文字多为 9–11.5 pt。缩到 PRD 双栏全宽 7 英寸时只剩 32–44%，约 3–5 pt，**印刷后基本读不清**。建议批准只改排版的重绘：数据不变，拆成较小的图，并逐点比对数值。终稿 v3 原样保留。
3. **图上的 "CMS Open Data" 标签。** 现在用的是 CMS 官方图的字体样式，与"不暗示背书"有冲突。建议随第 2 条一起改为中性标签。
4. **标题与体裁。** 推荐标题 1 和 PRD 长文。
5. **代码与派生数据是否公开。** 影响摘要最后一句和 Data Availability 声明。
6. **数字格式。** 建议正文和摘要用一位小数（例如 +0.2 (+7.7/−7.6)%），表格保留两位；校验脚本从冻结 JSON 的原始值舍入，不从报告里的两位小数再舍入。

### Phase 2 数字校验脚本的设计（只列方案，未写）

- `paper/numbers.tex` 由脚本从冻结 JSON 生成宏，正文只用宏，不手写结果数字。
- 校验项：宏与冻结 JSON 一致；D1–D30 都有落位标记；黑名单词不出现；`\cite` 键都在 `references.bib` 中且没有未引用条目；冻结文件的 SHA256 与清单一致。
- 参考文献已用 REVTeX 4.2（`apsrev4-2`）在草稿目录试编译通过。`apsrev4-2` 对 JHEP 条目不打印年份，投稿前要按 PRD 要求处理。
