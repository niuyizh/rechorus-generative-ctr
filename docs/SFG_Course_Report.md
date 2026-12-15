# 从特征交互到特征生成：基于 ReChorus 的 CTR 预测复现与字段效用分析

<!-- submission-metadata -->

## 摘要

点击率（CTR）预测需要综合用户、物品与场景特征，对同一次曝光下的候选内容给出可靠的点击概率。本项目以 ICML 2025 提出的监督式特征生成方法（Supervised Feature Generation, SFG）为研究对象，在 ReChorus 中复现论文式非对称 FM 解码（`SFGPaperFM`），同时实现保留原骨干结构的对称嵌入替换变体（`SFGFM`、`SFGDeepFM`、`SFGDCNv2`）。在 MovieLens-1M 与 MIND-Large 两套框架 CTR 数据上，以 `FM`、`DeepFM`、`DCNv2` 为基线，全部配置完成 3 个随机种子（0、1、2）独立训练，以 AUC 与 LogLoss 评估排序及概率校准质量。进一步，我们完成逐字段反事实消融、表示有效秩与相关性诊断，并提出逐样本逐字段轻量门控原型（`UtilitySFG*`）。完整结果表明：特征生成的收益显著依赖骨干结构、解码方式与数据集；低相关性或高有效秩并不必然提升预测；字段间效用存在明显异质性，但仅靠点击损失驱动的共享轻量门控主要对受损深层/交叉骨干起回撤修复作用，而在无门控 SFG 已占优的 FM 上反而削弱收益。

**关键词：** 推荐系统；点击率预测；监督式特征生成；ReChorus；字段消融；自适应门控

## 1. 背景与问题

在新闻推荐与信息流分发中，系统受算力与时延限制，通常先从海量物品库召回候选，再由精排模型综合多源特征估计条件点击概率 P(y = 1 | u, i, c)。仅依赖物品热度或平均分无法区分个体偏好，仅依赖用户和物品 ID 又容易过拟合高频共现；只有把身份、内容属性与上下文时间等稀疏多字段联合建模，才可能让相同物品在不同用户和场景下获得区分度更高的预测。本文聚焦离线点式二分类 CTR 评估，不将测试 AUC 变化直接等同于线上点击率收益。

传统模型为各字段学习独立嵌入，再以显式或隐式交互网络组合它们。FM 将稀疏类别投影为稠密向量，以字段对内积高效建模二阶交互；DeepFM 在 FM 旁并联共享嵌入的深层分支，兼顾低阶与非线性高阶关系；DCNv2 通过显式交叉层与深层分支协同建模有界高阶关系。三者在 ReChorus CTR 任务中代表浅层二阶、宽深并联与显式高阶交叉三类主流骨干，适合用于检验生成式范式的跨骨干稳健性。

Yin 等人［1］指出，静态原始嵌入反复直接参与交互，可能出现维度退化或交互两侧信息冗余。他们提出监督式特征生成范式：基于全部原始字段构造样本相关的生成表示，再与目标嵌入配对解码，全程由点击标签端到端监督，既不采样新物品 ID，也不引入独立重建损失。原论文使用 FuxiCTR 与 Criteo、Avazu；本项目在课程指定的 ReChorus［2］及其内置 CTR 流程中移植并对照，重点检验该方法跨框架与跨数据分布时的表现与机理。

## 2. 模型原理与实现

令一条曝光记录的第 i 个字段原始嵌入为 e<sub>i</sub>（维度 d），全部 F 个字段拼接成向量 x。类别与 ID 字段经嵌入表查询得到，连续日期字段经线性映射投影到维度 d。生成器为各字段分配独立投影 W<sub>i</sub>，按 g<sub>i</sub> = γ ReLU(W<sub>i</sub>x) 生成同维向量。实现将全部 W<sub>i</sub> 拼为单个无偏置线性层，单次矩阵乘法后重排为 F × d，与逐字段投影等价。实验取 F = 8、d = 64、γ = 1.0，生成层共 512 × 512 个可训练参数。由于源输入涵盖全部字段，同一电影或新闻在不同用户与时间下可获得动态语境化表示。

为区分生成器本身与解码方式的作用，我们在 ReChorus 中并行实现四类结构，整体架构如图 1 所示。

![图 1 四种特征交互/生成建模范式结构对比](figures/fig1_sfg_paradigms.png)

第一类为框架原生基线 `FM`、`DeepFM`、`DCNv2`。第二类为论文式非对称解码 `SFGPaperFM`：对所有 i < j 累加生成向量 g<sub>i</sub> 与原始目标嵌入 e<sub>j</sub> 的内积，加上原始线性项与偏置。字段顺序沿用 ReChorus 输入顺序，与官方 GE4Rec 的上三角配对一致；代码先计算生成向量的前缀和，再与 e<sub>2</sub> 至 e<sub>F</sub> 逐元素相乘求和，数值与逐对求和严格等价。第三类为可控对称替换变体：`SFGFM` 以生成向量间内积替换 FM 二阶项；`SFGDeepFM` 将生成向量送入 FM 与深层分支；`SFGDCNv2` 将其送入交叉层与深层网络（FM 与 DeepFM 保留原始一阶项）。该组变体统一控制骨干变量，不宣称等同于论文对 DeepFM 或 DCNv2 的逐层解码公式；后续逐字段消融与门控实验针对该组变体展开。

所有模型均接入框架的 `ContextReader`、`ContextCTRModel` 与 `CTRRunner`。网络输出 logit 经 sigmoid 得点击概率 p，以逐样本二元交叉熵损失 −[y log p + (1 − y) log(1 − p)] 的均值端到端更新原始嵌入、生成层、门控层与骨干参数。生成层不接收标签输入且不使用测试样本训练，统一按验证集 AUC 选最佳权重并在固定权重上评估测试集。

## 3. 数据与实验设置

两套数据均来自 ReChorus 随附 CTR 预处理流程，并脚本化以保证可复现。MovieLens-1M 原始为 1–5 分显式评分，按框架约定将 ≥ 4 分记为正例、其余为负例，不从未评分电影补采负样本；过滤频次小于 5 的实体后，按日期跨度的 80% 与 90% 切分 `train`、`dev`、`test`，并过滤测试中训练未见的实体，得训练 988,826、验证 5,425、测试 5,224 条。输入含用户与电影 ID、类型、标题编码及日期（连续浮点）、小时、星期和时段 8 个字段，反映评分二值化任务的迁移特性。

MIND-Large 读取官方有标签训练和验证档案，将新闻曝光列表拆成候选级记录并保留原始点击标签。迭代过滤低频实体后，以日序号 ≤ 5（前六天）为训练集，后续曝光按时间与会话划分为验证与测试集，同样过滤训练未见实体，得训练 83,396,057、验证 6,059,142、测试 5,649,538 条。新闻主类别与子类别替代电影类型与标题，其余字段同上。两组均考察已见实体条件下的时间外推，不涵盖冷启动评估。

所有对照保持骨干配置与训练超参数一致，不因加入生成器单独调参。优化器为 Adam，训练与评估批大小 1024，上限 200 轮，早停耐心值 10。MovieLens 学习率 0.001、权重衰减 0.0001；MIND 上 FM/DeepFM 学习率 0.0005、DCNv2 为 0.002，权重衰减 0。DeepFM 深层宽度分别为 `[512, 128]` 与 `[512, 64]`（dropout 0.2）；DCNv2 深层均为三层 256、三层交叉，两套数据分别用并联全秩与堆叠混合交叉。全部主实验与扩展门控实验均固定种子 0、1、2，完成 3/3 独立运行并报告均值与样本标准差。

评估指标选用 AUC（越大越好，度量正负样本排序质量，对单调变换不敏感）与 LogLoss（越小越好，惩罚概率校准偏差与自信错误）。二者可能给出不同排序，本文坚持同时汇报且不因先验比例不同而跨数据集直接比较 LogLoss 绝对值。

## 4. 主实验与结果分析

表 1 汇总了 7 个模型在两套数据集上全部 3 个种子的测试结果，图 2 展示跨骨干与跨数据集的指标分布。

**表 1  MovieLens-1M 与 MIND-Large 主实验测试集结果（3 种子均值 ± 样本标准差）**

<!-- main-results-start -->
| 模型 | ML AUC ↑ | ML LogLoss ↓ | ML | MIND AUC ↑ | MIND LogLoss ↓ | MIND |
| --- | --- | --- | --- | --- | --- | --- |
| FM | 0.7637 ± 0.0034 | 0.8882 ± 0.0311 | 3/3 | 0.6270 ± 0.0062 | 0.1880 ± 0.0270 | 3/3 |
| DeepFM | 0.7757 ± 0.0071 | 0.6257 ± 0.0125 | 3/3 | 0.6281 ± 0.0030 | 0.1976 ± 0.0027 | 3/3 |
| DCNv2 | 0.7904 ± 0.0030 | 0.5676 ± 0.0205 | 3/3 | 0.6289 ± 0.0037 | 0.1649 ± 0.0019 | 3/3 |
| SFGPaperFM | 0.7780 ± 0.0040 | 0.6324 ± 0.0319 | 3/3 | 0.6127 ± 0.0077 | 0.1829 ± 0.0051 | 3/3 |
| SFGFM | 0.7886 ± 0.0049 | 0.5777 ± 0.0082 | 3/3 | 0.6394 ± 0.0009 | 0.1562 ± 0.0002 | 3/3 |
| SFGDeepFM | 0.7894 ± 0.0040 | 0.5805 ± 0.0385 | 3/3 | 0.6203 ± 0.0069 | 0.1752 ± 0.0051 | 3/3 |
| SFGDCNv2 | 0.7854 ± 0.0085 | 0.5578 ± 0.0049 | 3/3 | 0.6174 ± 0.0038 | 0.1637 ± 0.0011 | 3/3 |
<!-- main-results-end -->

![图 2 主实验测试集对比](figures/fig2_main_benchmark.png)

对称替换组呈现清晰的骨干分化。MovieLens 上，`SFGFM` 相对 `FM` 的 AUC 提高 +0.0249、LogLoss 降低 -0.3105；`SFGDeepFM` 相对 `DeepFM` 的 AUC 提高 +0.0137、LogLoss 降低 -0.0452；而 `SFGDCNv2` 虽降低 LogLoss（-0.0098），AUC 却下滑 -0.0050。MIND 上这种分化进一步放大：`SFGFM` 仍在两项指标上全面领先，AUC 提升 +0.0124 达全表最高（0.6394）、LogLoss 降至 0.1562 且方差极小；而 `SFGDeepFM` 与 `SFGDCNv2` 的 AUC 分别下降 -0.0078 与 -0.0115，仅 LogLoss 改善。可见当前协议下，对称生成替换对浅层 FM 最稳定，但不适合对所有深层/交叉骨干一概替换。

进一步比较同一生成器下的非对称与对称 FM 解码。图 3 给出 `FM`、`SFGPaperFM` 与 `SFGFM` 在两套数据上的逐种子成对轨迹。

![图 3 FM 家族三种解码范式逐种子成对对比](figures/fig3_fm_decoders_paired.png)

<!-- paper-fm-comparison-start -->
ML_1MCTR 上，论文式解码已有 3/3 个成对种子：相较 FM，AUC 差 +0.0143，LogLoss 差 -0.2559；相较 SFGFM，AUC 差 -0.0106，LogLoss 差 +0.0546。

MINDCTR 上，论文式解码已有 3/3 个成对种子：相较 FM，AUC 差 -0.0143，LogLoss 差 -0.0052；相较 SFGFM，AUC 差 -0.0267，LogLoss 差 +0.0267。
<!-- paper-fm-comparison-end -->

二者共享相同的 512 × 512 生成器与训练设置，在 MIND 上却表现相反：`SFGPaperFM` 三个种子均弱于 `FM`，而 `SFGFM` 稳定占优。原因在于解码路径与尺度耦合差异：非对称解码仅将上三角左侧换为非负 ReLU 向量、右侧保留无符号约束的原始目标，交互幅值受字段顺序与原始尺度影响更大；在 MIND 单轮即达最佳验证 AUC 的高稀疏快收敛体制下，单侧替换更易发生梯度失配，而对称替换使乘积两侧共享一致尺度，更易被隐式正则化。

## 5. 独立扩展：字段效用、表示诊断与门控创新

针对主实验的骨干分化，我们提出并检验**字段生成效用假说（Generation Utility Hypothesis）**：已训练生成式 CTR 模型中，不同字段从特征生成获得的边际效用存在显著异质性，部分字段保留原始嵌入可能更优。围绕该假说展开三项递进扩展。

### 5.1 逐字段反事实消融

在 18 个已训练对称替换检查点（2 数据集 × 3 骨干 × 3 种子）上不重新训练，以完整生成前向为参照，每次仅将送入骨干的单个生成字段换回原始嵌入（源输入与其余字段不变）。定义 ΔAUC = AUC<sub>full</sub> − AUC<sub>restore</sub>、ΔLogLoss = LogLoss<sub>restore</sub> − LogLoss<sub>full</sub>，两者为正均表示保留该字段生成向量有利。全部 6 个配置的逐字段 ΔAUC 如图 4 所示。

![图 4 逐字段反事实消融 ΔAUC 分析](figures/fig4_field_ablation.png)

结果显示明显的字段异质性。MIND 上，`SFGDeepFM` 字段平均 ΔAUC 跨度达 0.0310，`user_id` 效用最高（+0.02896），而还原 `c_hour_c` 时两项均值均略改善（跨种子方差大于均值）；`SFGDCNv2` 跨度为 0.0175，还原 `item_id` 使 AUC 降 0.01091，但将新闻子类别 `i_subcategory_c` 还原为原始嵌入后，三组种子一致提升 AUC（平均 +0.00655）并降低 LogLoss（-0.00267）。MovieLens 上连续日期字段 `c_day_f` 扰动最大（`SFGFM` 下 ΔAUC 为 +0.15408），因连续投影与生成向量存在幅值差异，该跌幅混杂了尺度失配与语境损失。相反，MIND `SFGFM` 字段跨度仅约 2.5 × 10<sup>−7</sup>，单字段还原几乎无影响。

### 5.2 表示几何与有效秩诊断

为解释 MIND `SFGFM` 的近零消融现象并检验原论文的「降冗余」假设，我们在测试批次采集原始、生成及骨干张量（至多 65,536 条，取至多 4,096 条中心化样本做 SVD），以归一化奇异值熵的指数作为有效秩，并计算同一样本的平均余弦与展平 Pearson 相关性，结果如图 5 所示。

![图 5 表示几何诊断：有效秩与原始-生成相关性](figures/fig5_representation_diagnostics.png)

图 5(a) 揭示了 MIND `SFGFM` 的机理：生成嵌入整体有效秩从 159.59 骤降至 2.18，FM 二阶池化张量有效秩为 0.0。这说明该模型实质上压缩并静默了高噪声二阶交互，主要依靠稳健的原始一阶项取得最高 AUC 与最低 LogLoss；其余生成向量近零，单独还原一个字段无法恢复有效乘积，与近零消融完全一致。结合图 5(b)，全部 6 组原始-生成相关性均接近零（绝对值小于 0.04），但 ΔAUC 有正有负；MIND `SFGDCNv2` 有效秩甚至由 91.46 升至 98.97，AUC 却降 -0.0115。这些反例证明，低相关性或高有效秩不能直接当作提升预测的因果证据。

### 5.3 轻量逐样本逐字段门控原型（UtilitySFG）

受字段效用异质性启发，我们设计极轻量门控原型 `UtilitySFG`（图 1(d)）：将每样本各字段的原始与生成向量拼接，经跨字段共享的 32 维 MLP（ReLU + Sigmoid，仅增 4,161 参数）输出权重 α<sub>i</sub> ∈ (0, 1)，以 (1 − α<sub>i</sub>)e<sub>i</sub> + α<sub>i</sub>g<sub>i</sub> 融合后送入原骨干，全程仍由点击 BCE 损失联合训练。表 2 与图 6 展示全部 6 个场景（全部 3/3 成对种子）的对比结果。

**表 2  轻量门控原型（UtilitySFG）相对无门控 SFG 的同种子成对差值（全部 3/3 种子）**

<!-- utility-results-start -->
| 数据集 | 骨干 | 成对种子数 | 门控 − SFG AUC ↑ | 门控 − SFG LogLoss ↓ |
| --- | --- | --- | --- | --- |
| ML_1MCTR | FM | 3/3 | -0.02137 | +0.08777 |
| ML_1MCTR | DeepFM | 3/3 | -0.00830 | -0.00307 |
| ML_1MCTR | DCNv2 | 3/3 | +0.00523 | -0.00150 |
| MINDCTR | FM | 3/3 | -0.01320 | +0.02007 |
| MINDCTR | DeepFM | 3/3 | +0.00613 | +0.00333 |
| MINDCTR | DCNv2 | 3/3 | +0.01007 | +0.00397 |
<!-- utility-results-end -->

![图 6 轻量字段门控相对无门控 SFG 与基线的跨数据集对比](figures/fig6_utility_gate_comparison.png)

完整的 3/3 跨数据集结果呈现规律的双向分化。一方面，**在无门控 SFG 造成排序退化的深层/交叉骨干上，门控实现了显著修复**：MIND 上 `UtilitySFGDCNv2` 相对 `SFGDCNv2` 提升 +0.01007 AUC（0.6174 → 0.6275，三组全正，逼近基线 0.6289），`UtilitySFGDeepFM` 提升 +0.00613 AUC（0.6203 → 0.6265，三组全正，同时 LogLoss 0.1785 显著优于基线 0.1976）；MovieLens 上 `UtilitySFGDCNv2` 双指标改善（+0.00523 AUC、-0.00150 LogLoss），以 0.7906 AUC 和 0.5563 LogLoss 达到优于基线 DCNv2（0.7904 / 0.5676）的综合平衡。另一方面，**在纯生成已占优的 FM 与 ML DeepFM 上，门控反而拖累性能**：两套数据上的 `UtilitySFGFM` 分别下降 -0.02137 与 -0.01320 AUC 且 LogLoss 恶化，未能保住 `SFGFM` 的主要收益。这表明仅靠点击损失端到端训练跨字段共享小网络，难以兼顾不同量纲字段并自动对齐反事实效用，其作用更接近高复杂度骨干中的回撤安全阀。

## 6. 结论与局限

本项目在 ReChorus 中完成了监督式特征生成范式的完整移植、三类同任务基线对照（42 次主实验）、逐字段反事实消融、表示几何诊断及轻量门控探索（18 次扩展实验）。核心结论如下：（1）特征生成的效果强依赖骨干与解码方式，对称 `SFGFM` 跨数据集稳定优于 `FM`，论文式非对称 `SFGPaperFM` 在 MovieLens 获益但在 MIND 退化，直接全字段替换会损伤 MIND 上的深层与交叉骨干；（2）**字段生成效用假说获得支持（Supported）**，多组模型下字段边际效用差异显著，且表示诊断发现 MIND `SFGFM` 的二阶坍缩现象，驳斥了「低相关或高有效秩必然提分」的简单归因；（3）共享轻量门控 `UtilitySFG` 在三组受损深层/交叉骨干上有效拉回 AUC，但在纯生成已占优的 FM 上失效。

主要局限在于 MovieLens 评分代理标签与真实点击的语义差距、两套数据均过滤未见实体而无法评估冷启动、三组种子对高方差项估计有限，以及单字段还原未做等范数控制。后续可在验证集上结合字段专属门控或范数归一化先验实现选择性生成，并补做等范数替换、联合消融与冷启动分桶评测。

## 7. 小组分工与代码

<!-- submission-credits-start -->
**开源代码仓库：** [https://github.com/niuyizh/rechorus-generative-ctr](https://github.com/niuyizh/rechorus-generative-ctr)

注：公开仓库文档不含个人学号信息，课程提交版 Word/PDF 由 `scripts/render_sfg_course_report.py --metadata submission/report_metadata.json` 注入完整成员分工并导出。
<!-- submission-credits-end -->

## 参考文献

1. Yin M., Pan J., Wang H., et al. [From Feature Interaction to Feature Generation: A Generative Paradigm of CTR Prediction Models](https://proceedings.mlr.press/v267/yin25c.html). ICML, 2025, PMLR 267: 72393–72413.
2. Li J., Li H., He Z., et al. [ReChorus2.0: A Modular and Task-Flexible Recommendation Library](https://arxiv.org/abs/2405.18058). RecSys, 2024.
3. Rendle S. [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). ICDM, 2010.
4. Guo H., Tang R., Ye Y., et al. [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://ijcai.org/proceedings/2017/239). IJCAI, 2017.
5. Wang R., Shivanna R., Cheng D. Z., et al. [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). The Web Conference, 2021.
6. Harper F. M., Konstan J. A. [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). ACM TIIS, 2015.
7. Wu F., Qiao Y., Chen J.-H., et al. [MIND: A Large-scale Dataset for News Recommendation](https://aclanthology.org/2020.acl-main.331/). ACL, 2020.
