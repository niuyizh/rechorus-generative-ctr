# ReChorus SFG 复现指南

[原论文（ICML 2025）](https://proceedings.mlr.press/v267/yin25c.html) · [GE4Rec 官方代码](https://github.com/USTC-StarTeam/GE4Rec) · [ReChorus 上游](https://github.com/THUwangcy/ReChorus)（本项目基于 `c164ec4`）

## 环境与数据

实测环境为 Linux、Python 3.10.14、PyTorch 2.0.1+cu117、NumPy 1.24.4、Pandas 2.3.3、scikit-learn 1.7.2、SciPy 1.14.1。先按设备安装对应的 CUDA PyTorch，再安装其余依赖。下列命令均从仓库根目录执行：

```bash
python -m pip install numpy==1.24.4 pandas==2.3.3 scikit-learn==1.7.2 scipy==1.14.1 tqdm==4.65.2 PyYAML==6.0.1
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python scripts/prepare_ctr_data.py --dataset ml
```

MovieLens-1M 预处理脚本会从 [GroupLens](https://files.grouplens.org/datasets/movielens/ml-1m.zip) 下载压缩包。MIND 使用 [Microsoft MIND Large](https://msnews.github.io/#download) 的有标签训练和验证集，请遵守数据使用许可。本次检查中旧 Azure 地址拒绝匿名访问，以下使用 [Recommenders 镜像的固定版本](https://huggingface.co/datasets/Recommenders/MIND/tree/2115068f457b577f93a268fffe22373e45727d89)。将训练档案 `MINDlarge_train.zip` 保存为框架约定的 `MINDlarge.zip`：

```bash
mind_release=https://huggingface.co/datasets/Recommenders/MIND/resolve/2115068f457b577f93a268fffe22373e45727d89
curl --fail --location --retry 3 -o data/MIND_Large/MINDlarge.zip \
  "$mind_release/MINDlarge_train.zip"
curl --fail --location --retry 3 -o data/MIND_Large/MINDlarge_dev.zip \
  "$mind_release/MINDlarge_dev.zip"
python scripts/prepare_ctr_data.py --dataset mind
```

输出为 `data/ML_1MCTR/` 与 `data/MINDCTR/`，各含 `train.csv`、`dev.csv`、`test.csv`、`item_meta.csv`（制表符分隔）。脚本将上游的 MovieLens 和 MIND notebook CTR 流程改为命令行，按时间切分、过滤验证和测试中的训练未见 ID，并使用排序后的词典对 ID 编码。MIND CSV 和读取缓存占用十余 GiB 磁盘，预处理及训练读取需要显著更多的主机内存；首次建议单进程生成缓存，再考虑并行。重新生成数据后应把对应的旧 `ContextReader_context101.pkl` 移出数据目录再训练，避免使用旧缓存。数据及日志不上传。

## 模型与训练

| 模型 | 作用 |
| --- | --- |
| `FM`、`DeepFM`、`DCNv2` | 框架原生 CTR 基线 |
| `SFGPaperFM` | 生成侧与原始侧做非对称配对；沿用官方 FM 实现的 `i < j` 顺序与 ReChorus 训练协议 |
| `SFGFM`、`SFGDeepFM`、`SFGDCNv2` | 生成嵌入替换原嵌入后进入原骨干；不是原论文对各骨干的逐层解码实现 |
| `UtilitySFGFM`、`UtilitySFGDeepFM`、`UtilitySFGDCNv2` | 在替换变体上加入逐样本逐字段 raw/generated 门控 |

先单卡复现实验；已有数据缓存后，只需修改 `GPUS` 列表即可增减卡数。每张卡负责的实验串行，不进行分布式训练。多个数据集可由 `DATASETS` 指定，`MODELS` 用于筛选主实验模型，`SEEDS` 用于筛选随机种子。用 `PYTHON_BIN` 指定非默认 Python。

```bash
GPUS=0 DATASETS=ML_1MCTR MODELS='FM DeepFM DCNv2 SFGPaperFM' SEEDS=0 \
  SAVE_FINAL_RESULTS=0 EXTRA_ARGS='--num_workers 0' bash scripts/run_sfg_ctr_rechorus.sh

GPUS=0,1,2,3 SEEDS='0 1 2' SAVE_FINAL_RESULTS=0 EXTRA_ARGS='--num_workers 0' \
  bash scripts/run_sfg_ctr_rechorus.sh
python scripts/summarize_sfg_ctr_results.py

GPUS=0 MAX_JOBS=1 SEEDS='0 1 2' UPDATE_CSV=1 EXTRA_ARGS='--num_workers 0' \
  bash scripts/run_utility_sfg_ctr_rechorus.sh
```

`SAVE_FINAL_RESULTS=0` 仅跳过逐样本预测文件，不影响最终指标或最佳权重；MIND 单组可耗费数小时。第二条命令包含全部主实验，和第一条的重复配置无需两次执行。使用多个训练进程前先生成所选数据集的 reader 缓存，避免并发写入。日志位于 `log/`，权重位于 `model/`。

## 消融与表示分析

```bash
python scripts/sfg_generation_utility_analysis.py --gpu 0 --seeds 0,1,2 --out_dir results/sfg_analysis
python scripts/summarize_sfg_generation_utility.py
python scripts/summarize_utility_sfg_results.py
```

- `sfg_ctr_all_runs.csv` / `sfg_ctr_aggregate.csv`：主实验逐种子和均值、样本标准差。
- `field_generation_ablation*.csv`：一组权重下逐字段替换结果；`full_minus_disabled_auc` 与 `disabled_minus_full_logloss` 为正表示保留生成字段更好。
- `representation_metrics*.csv`：raw/generated 余弦、Pearson、有效秩及奇异值；不与论文的逐维相关矩阵直接等同。
- `utility_sfg_paired_comparison.csv`：只在数据集、骨干、种子相同的位置比较门控版、无门控 SFG 和原始基线；缺失结果留空。差值为门控版减参照，AUC 正值较优，LogLoss 负值较优。

全部表格位于 `results/sfg_analysis/`。建议公开上传代码、README、报告正文与结果 CSV；不要加入 `submission/`（含组员信息）、原始数据、处理后的数据、权重、运行日志及 smoke 测试输出。

## 导出图表与课程报告

在有 LibreOffice 和中文字体的环境中安装 `Markdown` 与 `matplotlib`，然后运行：

```bash
python -m pip install Markdown matplotlib
python scripts/plot_sfg_report_figures.py
python scripts/render_sfg_course_report.py --metadata submission/report_metadata.json
```

`plot_sfg_report_figures.py` 会直接基于 `results/sfg_analysis/` 下的汇总表格重新生成 `docs/figures/` 中的 6 张高清分析图；`render_sfg_course_report.py` 会同步结果表格与图表并在本地 `submission/` 输出 Word 和 PDF。个人信息文件是可选的，不随代码发布；不带 `--metadata` 也可导出不含个人信息的报告。
