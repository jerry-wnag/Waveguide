# WG-HD 动态探测、证据纯度与按需补探

[English overview](#reproduction) · [最新候选代码](wg_active/holdout.py) · [逐场景结果](wg_active/holdout.csv) · [原始数据](evidence/)

六轮实验均基于 [冻结版 4df9289](https://github.com/jerry-wnag/Waveguide/tree/4df9289ddb6c53bbcd16f24e9c7f4fc2d5e77530)。本目录保存实验副本和原始结果。所有场景均为合成数据，候选方法没有进入默认实现。

| 阶段 | 报告 | 关键数据 |
| --- | --- | --- |
| 1 | [基尼不纯度、香农熵与起点归属](purity/WG_purity_CN.md) | [同起点配对](purity/paired.csv) · [错误归属](purity/wrong.csv) |
| 2 | [动态探测与静态多跳图](wg_budget/WG_budget_CN.md) | [共同样本](wg_budget/common.csv) · [预算](wg_budget/budget.csv) |
| 3 | [探针消融与维度纠错](wg_correction/WG_correction_CN.md) | [消融](wg_correction/ablation.csv) · [结果](wg_correction/outcome.csv) |
| 4 | [首次跨界、历史截断与几何重估](wg_history/WG_history_CN.md) | [分组](wg_history/groups.csv) · [重估](wg_history/refit_groups.csv) |
| 5 | [反向探测与多轮反馈](wg_feedback/WG_feedback_CN.md) | [汇总](wg_feedback/summary.csv) · [逐轮结果](wg_feedback/rounds_summary.csv) |
| 6 | [按需补探与尺度分歧](wg_active/WG_active_CN.md) | [选点对照](wg_active/controls_summary.csv) · [留出汇总](wg_active/holdout_summary.csv) · [分场景族](wg_active/holdout_families.csv) |

## 证据更纯时，归属是否也更准确？

第 1 轮在 972 个交界起点中，有 895 个在下列四个阶段都有至少 8 个支撑点。按实例标签统计，逐起点等权。G8 和 H8 是不放回抽取 8 个支撑点时，基尼不纯度和香农熵的期望。A 为与起点属于同一实例的支撑点占比。

| 阶段 | G8 | H8（bit） | A |
| --- | ---: | ---: | ---: |
| S0 静态 16 近邻 | 0.2921 | 0.6406 | 75.20% |
| S4 随动标架探测 | 0.3334 | 0.7244 | 69.52% |
| S5 有效弦筛选 | 0.2709 | 0.5886 | 72.44% |
| S6 最终证书成员路径 | 0.2215 | 0.4852 | 70.73% |

从 S4 到 S6，混杂程度下降。但 S6 的同实例占比仍低于 S0。证据可能一致地指向相邻结构，需单独评价起点归属和最终聚类。

## 最新实验副本 scale8

第 6 轮先用 40 组场景比较按需补探与全点探测。按需补探使用了 8,719 / 58,565 个起点，在 39 组上与全点探测的维度和实例标签逐点相同。两种调度可以产生相同的错误。

随后在 8 个场景族中各取 3 个新种子，共 24 组、35,131 个前景点。adaptive8 对邻域估维不一致的点补探，用 8 个有效锚点与起点重估局部几何。scale8 在首轮额外选取 8 近邻和 12 近邻估维不同的点。knn8 是直接改用 8 近邻的静态对照。

| 方法 | 补探起点数 | 维度错误点数 | 维度 Macro-F1 | 前景实例 ARI | 跨维近邻误并率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen | 0 | 2,491 | 0.7683 | 0.4822 | 66.87% |
| knn8 | 0 | 832 | 0.9543 | 0.8557 | 25.92% |
| adaptive8 | 5,400 | 962 | 0.9194 | 0.8053 | 23.52% |
| scale8 | 6,350 | 689 | 0.9653 | 0.8832 | 17.15% |

表中计数为合计，后三列为场景等权平均。误并率统计有向 16 近邻中，真实维度不同的点对被分到同一预测簇的比例。留出的是随机种子，场景模板仍然相同。在间距 1.50 的场景族中，scale8 仍有 234 个维度错误，knn8 有 233 个。这里的结果不能直接推及真实扫描数据。

## Reproduction

This archive follows six synthetic WG-HD experiments from probe purity to adaptive geometric refitting. The candidate in `wg_active/holdout.py` is experimental. The holdout uses new random seeds within the same eight scene families.

根目录下运行以下命令。校验和还原只需 Python 3.10+ 标准库。[清单](evidence/manifest.json) 指定原始 ZIP 的分片顺序、大小和 SHA-256。四个较大的包以 6 MiB 分片保存，最后一片可能较小。脚本会自动拼接，核对六个 ZIP、[1,003 个包内文件](MEMBERS.sha256) 和可浏览副本。

```bash
python benchmarks/hd_experiments/restore.py
work="$(mktemp -d)/archive"
python benchmarks/hd_experiments/restore.py --output "$work"
```

输出路径须尚不存在。`$work/archives` 保存六个原始 ZIP，其余六个目录保存解压后的脚本、逐点记录、路径、预测和结果表。在线浏览目录仅展示报告、脚本和较小表格。运行实验请使用还原后的目录，保留所有相对路径。

以下命令复算第 1 轮纯度统计，检查第 6 轮调度，并重新运行 24 组留出实验。脚本会在临时工作目录中重写对应结果。复核环境为 Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、scikit-learn 1.8.0、pandas 2.2.3。

```bash
python -m pip install -e '.[benchmarks]' pandas
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$work/purity" && python score.py && python paired_check.py)
(cd "$work/wg_active" && python verify.py && python holdout.py)
diff -u benchmarks/hd_experiments/purity/paired.csv "$work/purity/paired.csv"
diff -u benchmarks/hd_experiments/wg_active/holdout_summary.csv "$work/wg_active/holdout_summary.csv"
```
