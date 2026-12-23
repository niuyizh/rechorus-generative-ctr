# 何时生成胜于交互？点击率预测中监督式特征生成的跨骨干实证与字段效用分析

> **When Does Feature Generation Beat Feature Interaction?**
> Reproduction, Cross-Backbone Benchmark, Field-Utility Counterfactual Analysis, and Adaptive Gating of *From Feature Interaction to Feature Generation: A Generative Paradigm of CTR Prediction Models* (ICML 2025) on top of the ReChorus CTR framework.

[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](./LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-5E8185.svg)](./requirements.txt)
[![Paper: ICML 2025](https://img.shields.io/badge/ICML%202025-PMLR%20v267-C69C72.svg)](https://proceedings.mlr.press/v267/yin25c.html)
[![Report PDF](https://img.shields.io/badge/Report-PDF-7B93A4.svg)](docs/SFG_Course_Report.pdf)
[![LaTeX Source](https://img.shields.io/badge/Report-LaTeX-8D7B91.svg)](docs/SFG_Course_Report.tex)

**快速直达：** [📄 正式研究报告（PDF）](docs/SFG_Course_Report.pdf) · [📝 XeLaTeX 源码（.tex）](docs/SFG_Course_Report.tex) · [📖 完整复现指南](docs/SFG_Reproduction.md) · [📊 实验汇总数据](results/sfg_analysis/)

---

## 1. 研究背景与核心贡献

传统点击率（CTR）预测模型依赖静态字段嵌入之间的显式或隐式特征交互（FM、DeepFM、DCNv2）。ICML 2025 论文 *From Feature Interaction to Feature Generation* [Yin et al.] 提出了**监督式特征生成（Supervised Feature Generation, SFG）**范式：由全部原始字段生成语境化表示并与目标嵌入配对解码，全程由点击损失端到端监督。

本项目在统一实验框架（ReChorus CTR 管线）下，在 **MovieLens-1M**（988K 训练样本）与 **MIND-Large**（83.4M 真实新闻曝光训练样本）上完成 **60 组 3 种子独立训练 + 18 个检查点逐字段反事实消融与几何诊断**，核心工作包括：

1. **论文复现与解码范式对照**：完整实现非对称上三角解码（`SFGPaperFM`，前缀和线性加速）与统一生成器下的跨骨干对称替换变体（`SFGFM`、`SFGDeepFM`、`SFGDCNv2`），与同任务基线（`FM`、`DeepFM`、`DCNv2`）在相同超参数与 3 随机种子（`0, 1, 2`）下公平对照。
2. **字段生成效用假说与表示坍缩诊断**：对 18 个已训练检查点执行逐字段反事实还原消融及 SVD 有效秩（Effective Rank）诊断，验证了不同字段生成效用的显著异质性（`Supported`），并揭示 MIND `SFGFM` 的二阶有效秩坍缩现象（`159.59 → 2.18`，二阶池化秩 `0.0`），反驳了“低相关或高有效秩必然提升 CTR”的简化归因。
3. **轻量逐样本逐字段自适应门控原型（`UtilitySFG*`）**：仅引入 4,161 个跨字段共享门控参数，端到端融合原始与生成嵌入 $\tilde{e}_i = (1-\alpha_i)e_i + \alpha_i g_i$；完整 3/3 成对实验表明门控能有效修复受损的深层/交叉骨干（在 MovieLens 上 `UtilitySFGDCNv2` 取得全场最高 AUC 与最低 LogLoss），同时明确了其在纯生成已占优的 FM 上的失效边界。

<p align="center">
  <img src="docs/figures/fig1_sfg_paradigms.png" width="92%" alt="四种特征交互与生成建模范式结构对比" />
</p>

---

## 2. 核心实验结果（全部 3 种子均值 ± 样本标准差）

| 模型类别 | 模型入口 | ML-1M Test AUC ↑ | ML-1M LogLoss ↓ | MIND Test AUC ↑ | MIND LogLoss ↓ |
| --- | --- | :---: | :---: | :---: | :---: |
| 原生基线 | `FM` | 0.7637 ± 0.0034 | 0.8882 ± 0.0311 | 0.6270 ± 0.0062 | 0.1880 ± 0.0270 |
| 原生基线 | `DeepFM` | 0.7757 ± 0.0071 | 0.6257 ± 0.0125 | 0.6281 ± 0.0030 | 0.1976 ± 0.0027 |
| 原生基线 | `DCNv2` | 0.7904 ± 0.0030 | 0.5676 ± 0.0205 | 0.6289 ± 0.0037 | 0.1649 ± 0.0019 |
| 非对称解码 | `SFGPaperFM` | 0.7780 ± 0.0040 | 0.6324 ± 0.0319 | 0.6127 ± 0.0077 | 0.1829 ± 0.0051 |
| 对称替换 | `SFGFM` | 0.7886 ± 0.0049 | 0.5777 ± 0.0082 | **0.6394 ± 0.0009** | **0.1562 ± 0.0002** |
| 对称替换 | `SFGDeepFM` | 0.7894 ± 0.0040 | 0.5805 ± 0.0385 | 0.6203 ± 0.0069 | 0.1752 ± 0.0051 |
| 对称替换 | `SFGDCNv2` | 0.7854 ± 0.0085 | 0.5578 ± 0.0049 | 0.6174 ± 0.0038 | 0.1637 ± 0.0011 |
| 轻量门控创新 | `UtilitySFGFM` | 0.7672 ± 0.0038 | 0.6655 ± 0.0988 | 0.6262 ± 0.0014 | 0.1762 ± 0.0010 |
| 轻量门控创新 | `UtilitySFGDeepFM` | 0.7811 ± 0.0012 | 0.5774 ± 0.0198 | 0.6265 ± 0.0038 | 0.1785 ± 0.0039 |
| 轻量门控创新 | `UtilitySFGDCNv2` | **0.7906 ± 0.0021** | **0.5563 ± 0.0143** | 0.6275 ± 0.0045 | 0.1677 ± 0.0052 |

- **关键发现 1**：`SFGFM` 在两套数据上均大幅超越 `FM`（ML-1M **+0.0249 AUC / −0.3105 LogLoss**；MIND-Large **+0.0124 AUC / −0.0318 LogLoss**，为 MIND 全场最高），而非对称 `SFGPaperFM` 在 ML-1M 上获益（+0.0143 AUC）却在 MIND 上低于 `FM`（−0.0143 AUC）。
- **关键发现 2**：逐字段反事实消融证实字段生成效用存在显著异质性（如 MIND `SFGDCNv2` 中 `item_id` 受益于生成，而 `i_subcategory_c` 还原为原始嵌入后三组种子一致提升 +0.0066 AUC）。
- **关键发现 3**：在无门控 SFG 造成排序下降的深层/交叉骨干上，`UtilitySFG` 显著拉回 AUC（MIND `DCNv2` **+0.0101**、MIND `DeepFM` **+0.0061**、ML `DCNv2` **+0.0052** 并超越原基线拿下 MovieLens 全场最优）。

<p align="center">
  <img src="docs/figures/fig2_main_benchmark.png" width="92%" alt="主实验跨数据集表现对比" />
</p>

---

## 3. 项目文件结构（核心新增模块）

```text
├── src/models/context/
│   ├── SFG.py                     # SFGGenerator、对称替换变体与 UtilitySFG 轻量门控核心实现
│   ├── SFGPaperFM.py              # 非对称上三角 FM 解码（前缀和加速）
│   ├── SFGFM.py / SFGDeepFM.py / SFGDCNv2.py
│   └── UtilitySFGFM.py / UtilitySFGDeepFM.py / UtilitySFGDCNv2.py
├── scripts/
│   ├── prepare_ctr_data.py        # MovieLens-1M 与 MIND-Large CTR 划分命令行预处理
│   ├── run_sfg_ctr_rechorus.sh    # 主实验 7 模型 × 2 数据集 × 3 种子训练脚本
│   ├── run_utility_sfg_ctr_rechorus.sh  # 轻量门控原型训练脚本
│   ├── sfg_generation_utility_analysis.py  # 逐字段反事实消融与有效秩/相关性诊断
│   ├── summarize_*.py             # 汇总 CSV 生成脚本
│   ├── plot_sfg_report_figures.py # 6 张莫兰迪学术配色分析图生成脚本
│   └── render_sfg_course_report.py # 学术排版 PDF / LaTeX (.tex) / Word 导出脚本
├── results/sfg_analysis/          # 全部 10 份结构化实验汇总 CSV（60 次训练 + 18 份消融诊断）
└── docs/
    ├── SFG_Course_Report.pdf      # 正式学术排版研究报告（PDF，含 3 张三线表与 6 张图）
    ├── SFG_Course_Report.tex      # 完整可编译 XeLaTeX 源码（ctexart + Times New Roman + booktabs）
    ├── SFG_Course_Report.md       # 报告 Markdown 源文件
    ├── SFG_Reproduction.md        # 详细环境配置、数据下载与端到端复现指南
    ├── Presentation_Notes.md      # 汇报讲解提纲与常见问题整理
    └── figures/                   # 6 张 300-DPI 学术分析图表
```

---

## 4. 快速复现

完整环境依赖、MIND 数据镜像下载与多卡调度细节请见 [完整复现指南 (docs/SFG_Reproduction.md)](docs/SFG_Reproduction.md)。

```bash
# 1. 安装基础依赖（先按本机 CUDA 安装 PyTorch）
python -m pip install numpy==1.24.4 pandas==2.3.3 scikit-learn==1.7.2 scipy==1.14.1 tqdm==4.65.2 PyYAML==6.0.1 matplotlib Markdown

# 2. 准备 MovieLens-1M CTR 数据（MIND-Large 见 docs/SFG_Reproduction.md）
python scripts/prepare_ctr_data.py --dataset ml

# 3. 运行主实验与汇总
GPUS=0 DATASETS=ML_1MCTR SEEDS='0 1 2' SAVE_FINAL_RESULTS=0 EXTRA_ARGS='--num_workers 0' bash scripts/run_sfg_ctr_rechorus.sh
python scripts/summarize_sfg_ctr_results.py

# 4. 运行逐字段反事实消融、表示诊断与轻量门控实验
python scripts/sfg_generation_utility_analysis.py --gpu 0 --seeds 0,1,2 --out_dir results/sfg_analysis
python scripts/summarize_sfg_generation_utility.py
GPUS=0 MAX_JOBS=1 DATASETS=ML_1MCTR SEEDS='0 1 2' UPDATE_CSV=1 EXTRA_ARGS='--num_workers 0' bash scripts/run_utility_sfg_ctr_rechorus.sh

# 5. 重新生成 6 张学术图表与报告（PDF / LaTeX / DOCX）
python scripts/plot_sfg_report_figures.py
python scripts/render_sfg_course_report.py
```

---

## 5. 致谢与引用

本项目基于开源推荐框架 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus)（commit `c164ec4`，MIT License）构建，复现对象为 ICML 2025 论文 [From Feature Interaction to Feature Generation](https://proceedings.mlr.press/v267/yin25c.html)（参考官方代码 [USTC-StarTeam/GE4Rec](https://github.com/USTC-StarTeam/GE4Rec)）。数据集、训练权重、日志与个人提交元数据均不包含在本仓库中。

```bibtex
@inproceedings{yin2025sfg,
  title={From Feature Interaction to Feature Generation: A Generative Paradigm of CTR Prediction Models},
  author={Yin, Mingjia and Pan, Junwei and Wang, Hao and others},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  volume={267},
  pages={72393--72413},
  year={2025}
}

@inproceedings{li2024rechorus2,
  title={ReChorus2.0: A Modular and Task-Flexible Recommendation Library},
  author={Li, Jiayu and Li, Hanyu and He, Zhiyu and Ma, Weizhi and Sun, Peijie and Zhang, Min and Ma, Shaoping},
  booktitle={Proceedings of the 18th ACM Conference on Recommender Systems (RecSys)},
  pages={454--464},
  year={2024}
}
```
