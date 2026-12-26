# DEVIANT 文献新颖性核查（Phase 1）

日期：2026-12-22。状态：待审阅。本文件只做文献核查和措辞建议，不含论文正文。

核查范围的边界：只覆盖公开的论文和预印本。ATLAS / CMS 的内部注记、未公开的标定，以及没有检索到的文献都不在内。因此所有"没有找到"都只能写成 "to our knowledge, among the papers examined"，不能写成 "first"。

---

## 0. 结论

1. **没有发现直接撞车。** 检索到的论文里，没有一篇同时具备"公开数据 + K_S0 位移径迹标定 + 传播到深度喷注标注器"。
2. **但 K_S0 标定本身不新，而且先例比原计划列出的多。** 本轮新补 5 篇必须引用的先例，其中最重要的是 **CMS arXiv:2201.05578**：它也在 Z→μμ 事件里用 K_S0 对比数据与模拟，也用质量谱模板拟合和小半径归一，并且按"半径"和"K_S0 的 p_T"两个变量给出修正。审稿人很可能会拿这一篇来问。
3. **三个可以站住的贡献点**（措辞见第 1–3 节）：
   - 公开地量化 K_S0 子径迹与给定信号在 (r, |d₀|, p_T) 三维上的重叠；
   - 在同一套公开全模拟上，对比三种选择在独立和相关丢径迹下的灵敏度，并报告一个负结果；
   - 一条可复现的审计链，包括闭合、留出、玩具和配对零注入，且如实给出它的失效处。
4. **原前提中有两处需要修正。**
   - "既有文献多按 r 或 |d₀| 评估 K_S0"不准确。实际用的是衰变半径或首击中半径，有时再加 |η| 或 p_T。按碰撞参数做的是宇宙线 μ 研究，不是 K_S0。
   - 11.9% / 27.8% 不是解析包络给出的。它们来自"真实数据 K_S0 子径迹 ≥ 10 条的格子"。解析包络在另一套选择下给出 21.8% / 41.5%。

---

## 1. 问题一：(r, |d₀|, p_T) 的 K_S0 覆盖缺口

### 1.1 既有做法（均已对照原文的方法或系统误差章节）

| 文献 | 变量 | 归一与用法 | 原文给出的大小 |
|---|---|---|---|
| ATLAS 2304.12867（LRT 性能） | \|η\| × 首击中半径 | 归一到两条子径迹都是主径迹的 K_S0；随机删径迹后重做顶点 | 每条 LRT 径迹 0.3–16.8% |
| ATLAS 1504.05162（8 TeV） | 4 个半径区 × 2 个 \|η\| 区；MC 按 \|η\| 和 p_T 重加权 | 随机删径迹 | 约 1% |
| ATLAS 1911.12575 | 半径 | 边带扣除 | 统一取 20% |
| ATLAS 2107.06092（H→aa） | 半径 r | 归一到束流管内；**比较过不相关删除与整顶点删除，结果相近** | 按 r 给出每条径迹的不确定度 |
| ATLAS 2204.11988（HNL） | **p_T × r_DV** | 沿用 2107.06092 的方法 | 最大 28% |
| ATLAS 2301.13866（DV + 喷注） | 半径 | 归一到小半径；逐径迹施加 | 事例数变化 14–17% |
| ATLAS 2410.16835（位移轻子） | **p_T × 首击中半径** | 引用 2304.12867 | 每条径迹 0.3–16.8% |
| ATLAS 2603.12051（DV + MET，2026） | r_DV | 归一到最内格；"track-killing" | 最大 18%（Higgs portal） |
| CMS 1411.6530（8 TeV） | L_xy，权重取自运动学分布 | 删 5% 径迹 | 5% |
| CMS 2201.05578（HNL） | **半径 × K_S0 的 p_T**，Z→μμ 事件，分年 | 模板拟合；归一到 0–0.5 cm | 一般偏离 1 不到 10%；2016 年数据在 4 cm 以上最大 30% |
| CMS 2402.15804（DV + MET） | d_BV（束流管以内） | 归一到 0.5–0.8 mm；逐径迹效率取顶点比的平方根 | 见 2.1 节 |
| CMS 2511.08212（低 p_T 径迹 DV，2026） | L_xy | 归一到小 L_xy；一次多项式边带 | 10–11% |

按碰撞参数做的数据–模拟对比用的是别的探针：
- CMS 1411.6977 和 2110.04809 用宇宙线 μ，得到效率随横向或纵向碰撞参数的变化；
- CMS 2312.07484 用 t t̄ 事件中与次级顶点匹配的径迹，按 |d_xy| 参数化。

**回答：** 是的，在已查的论文里，每个 K_S0 结果同时使用的变量不超过两个。但不能说"别人不考虑 p_T"，因为至少 3 篇用了 p_T，另有 2 篇做了运动学加权。

### 1.2 我们的量到底是什么

两个口径不能混用：

| 口径 | 选择 | m_S = 40 | m_S = 15 | 来源 |
|---|---|---|---|---|
| 解析包络，只要求 (r, \|d₀\|) | p_T > 2 GeV、\|d₀\| < 3.5 cm、1 < r < 25.5 cm 的信号径迹 | 47.9% | 77.2% | Step 0A §6 |
| 解析包络，加上 p_T | 同上 | 21.8% | 41.5% | Step 0A §6 |
| **格子占据（主口径）** | 可用信号喷注的全部真值匹配径迹；格子内 ≥ 10 条数据 K_S0 子径迹；4.4–25.5 cm | **11.9%** | **27.8%** | Stage 2A §4.2，Fig. 2 |

- 从 (r, |d₀|) 加到 (r, |d₀|, p_T)，包络覆盖降到一半左右。这一对数字是"为什么要看三维"的直接证据，建议进正文。
- 主口径的分母包含 r < 4.4 cm 的径迹（占匹配径迹 63.6% / 41.0%）。那里是归一参照区，K_S0 按构造没有标定能力。**不写明这一点，审稿人会认为 11.9% 是故意压低的。**
- 约 44% 的存储径迹没有真值匹配，不在分母中（Fig. 2c）。
- 包络 p_T|d₀| ≤ (0.206 + 0.0057 r) r 是两体衰变动量上限加 3.8 T 弯曲项，属于初等运动学，**不能声称是新结果**。新的只是用它来量化覆盖。

### 1.3 建议措辞

> In the K_S^0-based data–simulation comparisons that we examined [refs], the tracking efficiency is given as a function of at most two variables at a time: the decay radius or the radius of the first hit, in some cases combined with |η| or p_T. To our knowledge, none of them states which fraction of the tracks of a given signal lies in the joint (r, |d0|, p_T) region populated by the K_S^0 legs. We quantify this overlap with public data and simulation for two signal masses. The limit p_T|d0| ≤ (0.206 + 0.0057 r) r (GeV cm, r in cm) follows from two-body decay kinematics and the track curvature at 3.8 T. In cells with at least ten K_S^0 legs in data we find 11.9% (27.8%) of the truth-matched tracks of usable m_S = 40 (15) GeV signal jets. The denominator includes the tracks produced at r < 4.4 cm (63.6% and 41.0%), where the K_S^0 sample only provides the normalization.

**不可写：** "first K_S0 calibration of displaced tracks"；"previous analyses neglect p_T"；"ATLAS/CMS uncertainties are underestimated"；把两个质量点的数字推广到其他信号；把 11.9% / 27.8% 说成包络的结果。

---

## 2. 问题二：标注器与显式顶点在丢径迹下的灵敏度

### 2.1 与三篇指定文献及两篇新增先例的区别

| 文献 | 它做了什么 | 与本文的区别 |
|---|---|---|
| CMS 2402.15804 | ≥ 5 条径迹的拟合顶点；K_S0 得到逐径迹效率；五次方只用于恰好 5 条径迹的顶点（6–21%），更多径迹时可忽略 | 只评估顶点选择，没有在同一径迹损失下与喷注标注器对比。我们的顶点是 DOCA 团的简化版，**不是对该分析的复现** |
| ATLAS 2505.02429 | LRT 效率变化传到 PTF、ECF2、重做的顶点和 **transformer 喷注得分**；全部径迹不确定度对信号产额的影响低于 10% | **"把 K_S0 径迹不确定度传到 transformer"已有先例，不能声称是新的。** 它没有按选择类型拆开，也没有扫描损失的相关性 |
| ATLAS 2407.20127 | 顶夸克标注器；性能越高，系统误差往往越大（ResNet50 是例外），理论误差占主导 | 它比较的是**性能**与不确定度，不是"容量"与不确定度；不涉及位移径迹；原文说明不是标度因子测量 |
| ATLAS 2107.06092（新增） | 比较过不相关删除和整顶点删除 | **"考虑相关丢失"也有先例。** 我们新增的是连续的 ρ 扫描和三种选择并列 |
| CMS 2312.07484（新增） | 改变喷注中位移最显著的 3 条径迹的效率，得到位移喷注标注器的修正 | 按 \|d_xy\| 一维参数化，来自 t t̄ 样本；没有与顶点选择对比 |

### 2.2 数字与负结果的准确说法

每 1% 均匀径迹损失对应的 −Δε_S/ε_S（m_S = 40 GeV，基线 1.0，16 个哈希盐，误差为盐的标准误；Stage 2C §3.4 与 `stage2c_summary.json` 的 `t2_multisalt`）：

| 损失方式 | LightGBM | ParT | ≥ 5 径迹顶点 | 顶点 / LightGBM | 顶点 / ParT |
|---|---|---|---|---|---|
| 独立（ρ = 0） | 1.10 ± 0.03 | 1.18 ± 0.03 | 2.24 ± 0.06 | 2.03 ± 0.07 | 1.90 ± 0.07 |
| ρ = 1，按"喷注 × 间隙 × 格子"分组 | 1.15 ± 0.03 | 1.21 ± 0.03 | 1.27 ± 0.05 | 1.10 ± 0.04 | 1.05 ± 0.04 |

- **负结果：** ρ 从 0 到 1，两个标注器的灵敏度只变化 +0.05 / +0.03，与盐误差相当；m_S = 15 GeV 时反而下降（1.32 → 1.21，1.49 → 1.36）。所以"相关丢失会放大深度标注器偏差"在这组测试里没有得到支持。
- **趋同的原因是顶点的灵敏度下降**，不是标注器的灵敏度上升。
- **整喷注分组在 ρ = 1 时趋于 1 是构造决定的**（整个喷注一起丢），只能当作闭合检查，不能当物理结论。正文引用的 ρ = 1 数字必须来自格子分组。

### 2.3 必须写明的限定

- 顶点选择是单一工作点，基线 1.0 时 ε_S 只有 21.6% / 22.3%（m40 / m15），而标注器是 55.5% / 59.9%（m40，LightGBM / ParT，Stage 2B §2 基线 b）。比较的是**相对灵敏度**，不是同一工作点的性能。
- **顶点选择的 ε_B 在冻结报告和摘要里都没有找到**，而 Stage 2B 规则要求报告它。审稿人必问，见第 6 节第 1 条。
- 只有两个标注器、一种信号拓扑，不足以谈"容量越大越稳或越不稳"的一般规律。

### 2.4 建议措辞

> K_S^0-derived tracking uncertainties have already been propagated to a transformer-based jet score [ATLAS emerging jets], and correlated track removal has been compared with uncorrelated removal for a displaced-vertex selection [ATLAS H→aa]. Here we apply the same controlled track loss, with a continuously varied correlation, to a gradient-boosted tagger, a particle transformer and an explicit vertex requirement on the same public full-simulation sample. For independent losses at m_S = 40 GeV, the relative efficiency loss of the vertex requirement is 2.03 ± 0.07 (1.90 ± 0.07) times that of LightGBM (ParT). When losses are fully correlated within a jet, radial gap and map cell, the ratios fall to 1.10 ± 0.04 (1.05 ± 0.04). We find no evidence that correlated losses amplify the response of either tagger.

**不可写：** "deep taggers are more robust than vertexing" 作为普遍结论；"we reproduce the CMS ≥5-track vertex selection"；"higher capacity implies larger uncertainty"，或反过来。

---

## 3. 问题三：公开、可复现的标定审计链

### 3.1 逐个组件的先例

| 组件 | 已有先例 | 我们可以说的 |
|---|---|---|
| Z→μμ 中的 K_S0 数据–模拟对比 | CMS 2201.05578 | 在公开的 2016 G/H 数据上独立实现 |
| 质量谱边带或模板取产额 | 1911.12575、2201.05578、2511.08212 | 两种方法并列，并追查出差异来自 3 个 z ≥ 0.9 的格子 |
| 无拟合的几何配对，再用 g(r) 单列顶点器效率 | 未在已查论文中见到同样的拆分 | 工程上的拆分，用来避免把标准 V⁰ 顶点器的效率算进径迹效率；不宜当头条 |
| 有界与无界 p_T 外推 | 未见同样的对比；但有界主模型是**评审后**选定的 | 作为敏感度研究给出，附留出任务和配对响应 |
| 自助法、伪实验、注入检验 | 都是标准统计工具 | 新的是组合使用，并公开给出它不通过或不能证明的部分 |
| 公开数据上的位移顶点研究 | An 等 2107.11405（8 TeV；顶点效率取自 MC 真值） | 13 TeV、MiniAOD、径迹效率由数据约束 |
| 公开数据上的标注器研究 | 2611.15274（2016 顶标注器基准，系统误差明确留作后续）；2412.10504（预训练） | 我们补的是位移径迹这一项系统误差 |

### 3.2 建议定位

> This is a methodological study with public data. It provides a documented and reproducible chain from K_S^0 candidates to the uncertainty of a displaced-jet tagger, together with the diagnostics that show where the chain is, and is not, constrained by data. It is not a substitute for the calibrations performed within the ATLAS and CMS Collaborations, which have access to dedicated samples, detector conditions and internal corrections that are not public.

配套声明（CERN Open Data 门户的 CMS 说明页原文要求引用数据集 DOI，并声明 CMS 和 CERN 都不为使用者的成果背书）：

> This work uses data released by the CMS Collaboration through the CERN Open Data portal. It was carried out independently of the CMS Collaboration. Neither CMS nor CERN endorses this work.

### 3.3 2016 数据的一个必答问题

CMS 2201.05578 报告 2016 年数据在 4 cm 以上最大有 30% 的修正，原因是当时已知的径迹探测器读出低效。CMS 2111.08757 §9.3 说明该问题来自 APV25 前置放大器饱和，在 **2016-08-13** 调整参数后解决，并且有单独的 "MC with APV simulation"。

我们用的是 2016G/H 数据和不带 APV 标记的 UL16 模拟，按理都属于修复之后。这一点要在 Sec. II 写明，否则审稿人会问为什么我们没看到 30% 的偏离。**G/H 的起始日期在 Phase 2 写正文前还要找到可引用的出处**，目前没有核对。

---

## 4. 问题四：2024–2026 年撞车扫描

### 4.1 最接近的 5 组

| # | 文献 | 重合处 | 差异 | 引用位置 |
|---|---|---|---|---|
| 1 | **ATLAS 2505.02429**（emerging jets，13.6 TeV，2025）；姊妹篇 2510.12347（13 TeV，2026） | K_S0 的 LRT 不确定度传到 transformer 得分 | 内部数据；搜寻论文，不拆分选择类型，不扫描相关性，不讨论信号径迹的三维覆盖 | Sec. I 与 Sec. VI 开头 |
| 2 | **CMS 2511.08212**（2026）与 **ATLAS 2603.12051**（2026） | 最新的 K_S0 顶点数据–模拟对比，分别给出 10–11% 和最大 18% | 只按 L_xy 或 r_DV；用于顶点选择，不涉及喷注标注器 | Sec. I、Sec. IV |
| 3 | **ATLAS 2407.20127**（2024）；相关的 2509.19431（ML4PS 2025，生成器依赖与性能的权衡） | 标注器性能与系统误差的关系 | 瞬时喷注；不涉及位移径迹和 K_S0 | Sec. I、Sec. VI |
| 4 | **2611.15274**（2026-11，2016 CMS Open Data 顶标注器基准） | 公开全模拟上比较 BDT 与多个 transformer | 系统误差明确没有做；无 LLP | Sec. I |
| 5 | **2610.42143**（2026-10，CMS Open Data 中的奇异夸克极化） | 同样用 2016 MiniAOD 中的 V⁰ 候选 | 目标是 Λ 极化。原文指出其数据分不清软 Λ 的缺失来自产生子还是位移 V⁰ 的重建效率，这正好说明公开标定有需求 | Sec. I 动机 |

### 4.2 也应引用，但不构成竞争

- CMS 2409.10806（Run 3 GNN 位移喷注）：4–14% 是 GNN 建模对**信号产额**的不确定度。Sec. VII。
- CMS 2403.01556（emerging jets，GNN）：原文称位移径迹的数据–模拟效率差难以评估，把 d_xy > 4 cm 径迹的效率改变 10% 后接受度变化约 1%，没有另设不确定度。Sec. I 动机。
- CMS 2601.17544（LLP 触发综述）、TrackEff 2501.00857（唯象用的位移径迹效率工具，默认 Belle II 几何）、2510.00856（Delphes 中的图顶点算法）、2609.02781（分类器审计的统计方法）、2603.06524（ALEPH 存档数据标注器与 tag-and-probe）、2410.13947（MACK）、2512.03949（ATLAS q/g transformer）。

### 4.3 检索记录与局限

- INSPIRE：12 组题名 / 摘要检索，5 组全文检索（其中 3 组返回 0 条，INSPIRE 全文索引不完整，**0 条不能当证据**）。
- INSPIRE 引用链：查了 2304.12867、2402.15804、2403.01556、2407.20127、1912.12238、2409.10806、2505.02429 的全部引用文献，筛 2024 年以后的标题。本轮新增的 2511.08212、2603.12051 就是这样找到的。
- arXiv API 15 组，网页检索 7 组。摘要同时含 "CMS Open Data" 与 "long-lived" 的 2024–2026 论文为 0 条。
- 看过但不准备引用，或没有找到相关内容的：2403.15332、2503.16213（K_S0 LRT，约 1.3%）、2603.01991、2605.07585、1811.07991、2012.01581、2402.18658、2403.04584、2601.17576、2505.19689、2405.05048、2608.18331、2609.26695、2605.07471。2503.13092 的正文没有取到。
- **建议投稿前一周再扫一次**，重点看第 1、2、4 组作者的新文章。

### 4.4 撞车风险

- 直接撞车：**低**。
- 被认为"增量不足"：**中**。主要来自第 1 条（transformer 传播）和 CMS 2201.05578（Z→μμ 中的 K_S0）。对策是在引言里主动写出这两篇，把贡献限定在第 1–3 节的三点。

---

## 5. 措辞黑名单（Phase 2 校验脚本可直接使用）

- 新颖性：first、unprecedented、novel calibration、state-of-the-art；"previous analyses ignore p_T"。
- 归属：任何暗示 CMS 官方结果的写法，例如 "CMS preliminary"、"we, the CMS…"、"CMS calibration"（指本工作时）。
- 已撤回：斜率 1.02 或"响应无衰减"；"完整区间偏保守"；"nominal 欠覆盖是方法学发现"；ρ* 或 2/(2−ρ) 作为主口径；CMS-DP-2018-050。
- 口径错误：把 11.9% / 27.8% 说成包络覆盖；把 4–14% 说成打分差异；把 ±2.3% 说成 CMS 给出的位移径迹或逐径迹不确定度。

---

## 6. 核查中发现、需要你决定的问题

以下都没有动冻结文件。

1. **显式顶点的 ε_B 没有报告。** `stage2b_rules.json` 要求给出 LO 检验份上的 ε_B，但 `loss_rho.json`、Stage 2B/2C 报告和摘要里都没有。正文做 2.03 / 1.90 的对比时，审稿人会问两种选择的本底水平是否可比。补算需要跑一次评估，属于红线，要你批准；不批准就在正文写明没有给出。
2. **图注和报告中一处事实错误。** `captions.md` 与 `stage2c_report.md` 写联合标注器"自 Stage 1B 起冻结"。实际上架构在 Stage 1B 定下，联合 m_S = 15 + 40 训练在 **Stage 2B** 完成（`models/stage2b/`）。正文建议写："architectures fixed first, joint training done once, not retrained afterwards"。
3. **图上的 "CMS Open Data" 标签用的是 CMS 官方字体样式。** 5 张终稿图左上角都是粗体 "CMS" 加斜体 "Open Data"（mplhep CMS 样式）。这与"绝不暗示官方背书"有冲突的风险。建议批准只改标签，例如 "CMS 2016 Open Data (this work)"；不改就必须在每个图注里写明独立完成。
4. **ParT 无界斜率的舍入。** 清单是 2.15 ± 0.21，图注写成 2.1 ± 0.2。正文统一用 2.15 ± 0.21。
5. **2016 Golden JSON（记录 14220）没有 DOI。** 官方记录里就没有这个字段，只能引用记录网址。其余 23 个记录都有 DOI。
6. **公开的 2016 宇宙线 μ 数据：** 12-22 在门户检索 "Cosmics Run2016" 为 0 条，按 "cosmic" 检索 2016 年只有触发配置类记录。可以写 "we did not find a public 2016 cosmic-muon dataset"。

---

## 7. 逐条核验状态

说明：
- **已读原文**：读过与本文引用目的相关的章节（方法或系统误差），不等于通读全文。
- **已读摘要/节选**：只读了摘要或少量段落，写正文时只能引用摘要层面的内容。
- **已核元数据**：标题、作者、期刊、年份、DOI 与 INSPIRE / Crossref / DataCite / 官方页面一致，没有读正文。

`references.bib` 共 89 条，全部做过联机比对，没有重复键。

<!-- STATUS -->
统计：已读原文 24 条，已读摘要/节选 16 条，已核元数据 49 条，合计 89 条（Phase 1）；Phase 2 新增 1 条，共 90 条。

- `ATLAS:2023nze`（arXiv:2304.12867）：**已读原文**。§6.3 K_S0 对比与 Table 3
- `ATLAS:2015oan`（arXiv:1504.05162）：**已读原文**。系统误差节
- `ATLAS:2017tny`（arXiv:1710.04901）：**已读原文**。系统误差节
- `ATLAS:2019jcm`（arXiv:1911.12575）：**已读原文**。系统误差节
- `ATLAS:2021jig`（arXiv:2107.06092）：**已读原文**。系统误差节，含整顶点删除的脚注
- `ATLAS:2022atq`（arXiv:2204.11988）：**已读原文**。系统误差段
- `ATLAS:2023oti`（arXiv:2301.13866）：**已读原文**。§7.3
- `ATLAS:2024vnc`（arXiv:2410.16835）：**已读原文**。系统误差节
- `ATLAS:2025bsz`（arXiv:2505.02429）：**已读原文**。系统误差节
- `ATLAS:2025lfx`（arXiv:2510.12347）：**已读原文**。系统误差节
- `ATLAS:2026gcd`（arXiv:2603.12051）：**已读原文**。§6.2 与 Fig. 7–8 图注
- `CMS:2014wda`（arXiv:1411.6530）：**已读原文**。系统误差节
- `CMS:2014hka`（arXiv:1411.6977）：**已读原文**。径迹效率与系统误差节
- `CMS:2019dqq`（arXiv:1912.12238）：**已读原文**。方法与效率修正节
- `CMS:2021tkn`（arXiv:2104.13474）：**已读原文**。系统误差节
- `CMS:2021kdm`（arXiv:2110.04809）：**已读原文**。系统误差节
- `CMS:2022fut`（arXiv:2201.05578）：**已读原文**。位移径迹效率段与 Fig. 5 图注
- `CMS:2023jqi`（arXiv:2312.07484）：**已读原文**。系统误差节
- `CMS:2024gxp`（arXiv:2403.01556）：**已读原文**。系统误差节
- `CMS:2024trg`（arXiv:2402.15804）：**已读原文**。K_S0 与系统误差节
- `CMS:2024xzb`（arXiv:2409.10806）：**已读原文**。系统误差节与结果
- `CMS:2025qkk`（arXiv:2511.08212）：**已读原文**。§6 与 Fig. 8 图注
- `CMS:2026blj`（arXiv:2601.17544）：**已读摘要/节选**。全文关键词检索，没有 K_S0 内容
- `CMS:2018dxg`（arXiv:1811.10021）：**已读原文**。径迹效率 2.3% 的原句及其引用
- `CMS:2010mua`（CMS-PAS-TRK-10-002）：**已读摘要/节选**。只读了 CDS 摘要：第四种方法为 D0 四体/二体比；全文没有取到
- `Qu:2022mxj`（arXiv:2202.03772）：**已读摘要/节选**。摘要与结构节选；页码核对 PMLR 官方页
- `Ke:2017hft`：**已核元数据**。核对 NeurIPS 官方页
- `ATLAS:2024rua`（arXiv:2407.20127）：**已读原文**。结果与讨论节
- `Sheldon:2024sbe`（arXiv:2410.13947）：**已读摘要/节选**。摘要
- `Gambhir:2025xim`（arXiv:2509.19431）：**已读摘要/节选**。摘要与引言
- `ATLAS:2025ycg`（arXiv:2512.03949）：**已读摘要/节选**。摘要与输入变量表
- `Defranchis:2026wyw`（arXiv:2603.06524）：**已读摘要/节选**。摘要
- `Fernandez-Barrios:2026prf`（arXiv:2609.02781）：**已读摘要/节选**。摘要
- `Kumari:2026uly`（arXiv:2611.15274）：**已读摘要/节选**。摘要与系统误差、展望段
- `An:2021yqd`（arXiv:2107.11405）：**已读摘要/节选**。摘要与顶点效率段
- `Amram:2024fjg`（arXiv:2412.10504）：**已读摘要/节选**。摘要
- `Bertholet:2025lcr`（arXiv:2501.00857）：**已读摘要/节选**。摘要
- `Kriewald:2025eiy`（arXiv:2510.00856）：**已读摘要/节选**。摘要
- `Kats:2026ruf`（arXiv:2610.42143）：**已读摘要/节选**。Λ 的 p_T 谱与重建效率段
- `CMS:2008xjf`（10.1088/1748-0221/3/08/S08004）：**已核元数据**
- `CMS:2014pgm`（arXiv:1405.6569）：**已核元数据**
- `CMS:2017yfk`（arXiv:1706.04965）：**已核元数据**
- `CMS:2021ime`（arXiv:2111.08757）：**已读摘要/节选**。§9.3 中 APV25 一段
- `Petrucciani:2015gjw`（arXiv:1702.04685）：**已核元数据**。文章号按 Crossref 改为 072052
- `CMS:2011jlm`（arXiv:1102.4282）：**已读摘要/节选**。§3 V0 重建段
- `Cacciari:2008gp`（arXiv:0802.1189）：**已核元数据**
- `Cacciari:2011ma`（arXiv:1111.6097）：**已核元数据**
- `ParticleDataGroup:2024cfk`（10.1103/PhysRevD.110.030001）：**已核元数据**
- `Alwall:2014hca`（arXiv:1405.0301）：**已核元数据**
- `Alwall:2007fs`（arXiv:0706.2569）：**已核元数据**
- `Frederix:2012ps`（arXiv:1209.6215）：**已核元数据**
- `Nason:2004rx`（arXiv:hep-ph/0409146）：**已核元数据**
- `Frixione:2007vw`（arXiv:0709.2092）：**已核元数据**
- `Alioli:2010xd`（arXiv:1002.2581）：**已核元数据**
- `Sjostrand:2014zea`（arXiv:1410.3012）：**已核元数据**
- `CMS:2019csb`（arXiv:1903.12179）：**已核元数据**
- `NNPDF:2017mvq`（arXiv:1706.00428）：**已核元数据**
- `GEANT4:2002zbu`（10.1016/S0168-9002(03)01368-8）：**已核元数据**
- `Paszke:2019xhz`（arXiv:1912.01703）：**已核元数据**
- `Loshchilov:2017bsp`（arXiv:1711.05101）：**已核元数据**
- `Harris:2020xlr`（10.1038/s41586-020-2649-2）：**已核元数据**
- `Virtanen:2019joe`（10.1038/s41592-019-0686-2）：**已核元数据**
- `Hunter:2007ouj`（10.1109/mcse.2007.55）：**已核元数据**
- `uproot`（10.5281/zenodo.4340632）：**已核元数据**。DataCite 概念 DOI；版本 5.7.6
- `awkward`（10.5281/zenodo.4341376）：**已核元数据**。DataCite 概念 DOI；版本 2.13.0
- `CMSOD:DoubleMuon2016G`（10.7483/OPENDATA.CMS.UWT2.PUOE）：**已核元数据**。官方记录 30505；DOI 与 DataCite 一致
- `CMSOD:DoubleMuon2016H`（10.7483/OPENDATA.CMS.3ZPY.ZXXN）：**已核元数据**。官方记录 30538；DOI 与 DataCite 一致
- `CMSOD:GoldenJSON2016`：**已核元数据**。官方记录 14220；官方记录没有 DOI
- `CMSOD:DYLO`（10.7483/OPENDATA.CMS.V4BX.A32I）：**已核元数据**。官方记录 35670；DOI 与 DataCite 一致
- `CMSOD:DYNLO`（10.7483/OPENDATA.CMS.ZIZ9.0YL1）：**已核元数据**。官方记录 35668；DOI 与 DataCite 一致
- `CMSOD:WminusH_mS40_ctau10`（10.7483/OPENDATA.CMS.3HJY.1FW5）：**已核元数据**。官方记录 70206；DOI 与 DataCite 一致
- `CMSOD:WplusH_mS40_ctau10`（10.7483/OPENDATA.CMS.2LP7.AKFI）：**已核元数据**。官方记录 71052；DOI 与 DataCite 一致
- `CMSOD:ZH_mS40_ctau10`（10.7483/OPENDATA.CMS.BMFS.7GT6）：**已核元数据**。官方记录 74177；DOI 与 DataCite 一致
- `CMSOD:ggH_mS40_ctau10`（10.7483/OPENDATA.CMS.PC7Y.C5X6）：**已核元数据**。官方记录 36239；DOI 与 DataCite 一致
- `CMSOD:ggZH_mS40_ctau10`（10.7483/OPENDATA.CMS.WLL4.KEBZ）：**已核元数据**。官方记录 36664；DOI 与 DataCite 一致
- `CMSOD:WminusH_mS40_ctau100`（10.7483/OPENDATA.CMS.KYRS.FVDF）：**已核元数据**。官方记录 70204；DOI 与 DataCite 一致
- `CMSOD:WplusH_mS40_ctau100`（10.7483/OPENDATA.CMS.48LY.V067）：**已核元数据**。官方记录 71050；DOI 与 DataCite 一致
- `CMSOD:ZH_mS40_ctau100`（10.7483/OPENDATA.CMS.PBI1.EIOW）：**已核元数据**。官方记录 74175；DOI 与 DataCite 一致
- `CMSOD:ggH_mS40_ctau100`（10.7483/OPENDATA.CMS.A2F6.3F1D）：**已核元数据**。官方记录 36237；DOI 与 DataCite 一致
- `CMSOD:ggZH_mS40_ctau100`（10.7483/OPENDATA.CMS.W46I.N85T）：**已核元数据**。官方记录 36662；DOI 与 DataCite 一致
- `CMSOD:WminusH_mS15_ctau10`（10.7483/OPENDATA.CMS.Y1BZ.KHSF）：**已核元数据**。官方记录 70186；DOI 与 DataCite 一致
- `CMSOD:WplusH_mS15_ctau10`（10.7483/OPENDATA.CMS.F0O6.SRNB）：**已核元数据**。官方记录 71028；DOI 与 DataCite 一致
- `CMSOD:ZH_mS15_ctau10`（10.7483/OPENDATA.CMS.SMFG.ALQT）：**已核元数据**。官方记录 74153；DOI 与 DataCite 一致
- `CMSOD:ggH_mS15_ctau10`（10.7483/OPENDATA.CMS.19TZ.59XB）：**已核元数据**。官方记录 36231；DOI 与 DataCite 一致
- `CMSOD:ggZH_mS15_ctau10`（10.7483/OPENDATA.CMS.05NL.UVOC）：**已核元数据**。官方记录 36640；DOI 与 DataCite 一致
- `CMSOD:WminusH_mS15_ctau100`（10.7483/OPENDATA.CMS.JZLX.D3X1）：**已核元数据**。官方记录 70184；DOI 与 DataCite 一致
- `CMSOD:ZH_mS15_ctau100`（10.7483/OPENDATA.CMS.WCV3.52NW）：**已核元数据**。官方记录 74151；DOI 与 DataCite 一致
- `CMSOD:ggH_mS15_ctau100`（10.7483/OPENDATA.CMS.ESL9.VE5H）：**已核元数据**。官方记录 36229；DOI 与 DataCite 一致
- `CMSOD:ggZH_mS15_ctau100`（10.7483/OPENDATA.CMS.1V14.D69A）：**已核元数据**。官方记录 36638；DOI 与 DataCite 一致
- `CMSOD:LumiInfo2016`（记录 1059，无 DOI）：**已读原文**。Phase 2 新增；读过门户记录说明与其中 `Run2016Glumi.txt`、`Run2016Hlumi.txt`：G 从 run 278820（2016-08-14 11:00）开始，H 从 run 281613（2016-09-25 06:03）开始
