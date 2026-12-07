# Waveguide-HD 原型

Waveguide-HD 可由 `waveguide` 命令或 `WaveguideHD` 类调用。3D 输入可用 `--hd` 启用 HD 流程，其他环境维数自动进入 HD 流程。Git 标签 `v1.0-indexed-reference` 标记用于逐点回归的源代码。`--portable` 强制使用任意维实现。

## 细丝续接与配对复验

原六组验证的 492 个 1D 点中，有 74 个被通用路径标成 2D 或 3D，其余点也会在混维邻域两侧形成独立碎片。修复先用更细的局部切空间提出候选，然后从可靠线段两端的观测位移估计方向和步距。两端必须互相认可，串联路径内要有间距连续的实测点。折角要求唯一出射分支，并检验反向支路和内侧角平分线的支撑。改判的线点仅保留经过 1D 核验的连接。前景粗筛也检查到达端邻域尺度，并在具有四个连续观测的窄轴上复核漏筛的细丝点。

| 50D 配对条件 | 修复前 portable 1D IoU | 复跑 compatibility 1D IoU | 修复后 portable 1D IoU | 修复后 portable 前景 ARI |
|---|---:|---:|---:|---:|
| 无噪 | 0.6303 | 0.9725 | **0.9958** | 0.9958 |
| 30% 等距杂点 | 0.4254 | 0.8453 | **0.8930** | 0.9856 |
| 50% 等距杂点 | 0.3517 | 0.7561 | **0.8022** | 0.9654 |
| 50% 杂点与中度附着噪声 | 0.5553 | — | **0.5983** | 0.9929 |
| 50% 杂点与强附着噪声 | 0.5972 | — | **0.6471** | 0.8568 |

表内每行取原六组验证场景的均值。修复前为提交 `4f16c28` 的实测，compatibility 使用当前的共同前景筛选。两组附着噪声实际扰动了三维嵌入的正交补，使用显式法向收缩。高比例杂点下的前景 ARI 仍低于兼容路径的 0.9961 和 0.9965。中度与强附着噪声下，少数长细丝仍被分成多段。

| 回归检查 | 结果 |
|---|---|
| 原 3D 兼容路径 | 18/18 组的实例标签、维数与原 V1 存档逐点一致 |
| 任意维路径的等距对照 | 无噪、30% 与 50% 杂点各六组，从 3D 升至 20D 或 50D 的 36/36 对标签、维数逐点一致，配对统一使用精确分块索引 |
| 1D 归属 | 验证集中的 90° 折线恢复 78/78，六组中的 1D 误定维从 74/492 降至 1/492 |
| 独立续接 | 54/54 组通过，覆盖 90° 折线、相位扰动圆环、T 形、60° 斜交双线、1D 接触 2D 与 2–6 倍步距的真空间隙 |
| 局部体支撑 | 3D 三正交薄片 **0/216** 体误判，立方体角点 **216/216** 通过。50D 等距副本分别为 **0/36** 和 **36/36**。20D、50D 的定向 4D 单形对照合计 **12/12** 实体通过，**0/12** 四超平面并集误判 |

等距杂点对照把 3D 前景和背景一起做等距变换。真实额外坐标噪声对照在嵌入正交补上生成附着高斯扰动和背景。背景比例按合成后的点数计。前景 ARI 中，误拒绝的前景点仍以 `-1` 参与计分。严格的 4D 对照用实际观测轴向端点核验有限采样下的本地体支撑。

## 支撑、平滑与接口

| 协议 | 正常职责 |
|---|---|
| `SpatialIndex` | 邻居批量查询和局部球查询。12 维以内默认 KD-Tree，更高维且不超过两万点默认分块精确距离，更大点集使用 BallTree |
| `SupportOracle` | `seed_mask` 决定种子资格，`advance` 从惯性锥内确认前进及质心，`supports` 判定直弦位置的局部支撑 |
| `WaveguideCore` | 任意维 Angular FPS、正交切法分解和最小旋转运输，用列主元 QR 选单形，再验证条件数、体心和内球 |
| `ChannelMerger` | 同维候选边由主夹角和平均切空间的弦向残差约束。通道连通后处理边界归属，默认对被拒点输出 `-1`，支持强制全量归属 |

默认 `RobustDistanceOracle` 使用相对对数八近邻距离找稀疏候选。它检查候选附近的独立方向见证，避免把稀疏细丝直接视为背景。占据查询以通过种子筛选后的观测点为证据，并在拒判模式下要求邻近的第二观测。因而拒判读数既受粗筛影响，也受可见几何影响。实数距离及观测步距决定容差，不用环境体积估计密度。

精确落在三维子空间的输入有 V1 兼容路径，保留了原几何代码。该路径使用共同种子筛选与标签归属接口，继续采用 V1 原本的步进和体核验。自定义 Oracle 和指定 `--portable` 的运行进入任意维路径，三个回调都能接管对应判据。

各坐标独立噪声的单点 RMS 是 $\sqrt{D-d}\,\sigma_0$，两点噪声差的 RMS 为 $\sqrt{2(D-d)}\,\sigma_0$。它们描述典型尺度。固定成员且独立零均值时，八个点的等权质心有原坐标方差的八分之一。受控测试实测方差比是 **0.1248**。真实锥内选择会改变成员，可能随曲率、密度和交叉产生偏差。只切换步进质心的附着噪声对照得到相同的分簇值，前表的改善来自额外的一次法空间受限收缩 `--smooth`。

当单形沿正交单位轴取端点，体心方向在每个轴上的绝对分量为 $1/\sqrt d$。若每个超平面的法向厚度有已知上界 $\sigma$，且占据容差为 $\epsilon$，则 $r/\sqrt d > \sigma+\epsilon$ 保证该对角体心样本位于所有厚度带之外。`--normal-bound` 用这个条件检查严格核验的尺度裕度。独立但不正交的方向需看实际投影。高斯标准差自身不能充当有界厚度。有限采样覆盖和内球分辨率依然影响实体召回。

## 正向参照范例

`examples/dynamics.py` 生成 1D 极限环、2D 不变环面和 3D 实心吸引集的状态样本。极限环对应稳定径向动力与匀速相位。环面上两相位以比值 $1:\sqrt 2$ 匀速前进。实心球对应球内旋转、球外径向收缩的动力系统，样本来自初始状态集合。极限环和环面的子午截线在两处相交。采样直接从这些解析集合生成，并使用相位或空间网格内的扰动。

观测映射把非线性余弦特征拼到潜在状态上，再统一正交旋转。无噪前景的中心化观测矩阵在 $10^{-6}$ 容差下数值秩达到环境维数。背景在高维观测包围盒独立均匀采样，带噪实验加入前景观测 RMS 为 $0.30h$ 的各向同性高斯扰动，其中 $h$ 是清洁观测的中位局部步距。三个方法使用同一输入及自动簇数。SMCE-local 使用近邻候选词典与谱聚类，表内三行取三个种子均值。

| 50D，30% 杂点与观测噪声 | 前景 ARI | 1D IoU | 维数宏 F1 | 杂点 F1 |
|---|---:|---:|---:|---:|
| Waveguide-HD portable | **0.9452** | **0.9891** | **0.9840** | **1.0000** |
| HDBSCAN | 0.1761 | 0.1704 | — | 0.9811 |
| SMCE-local | 0.1237 | 0.7052 | — | 0.0000 |

同条件的 20D 前景 ARI 为 0.9329，1D IoU 为 0.9472。50D 正向范例的真值为 3 簇，三个带噪种子都输出 4 簇。这个受控合成范例展示了密集采样的混维几何与均匀杂点条件下的行为。

## 适用范围与已知边界

Hopkins 155 保留为稀疏轨迹对照。原实验的 `1R2RC` 和 `1R2RCR` 分别有 459 条 58D 轨迹和 482 条 48D 轨迹。`benchmarks.run_domain_boundaries` 可读取这两段和官方目录里的 `*_truth.mat`。这两段的标签是真实运动实例，评估指标限于实例及注入离群拒判。[Hopkins 155 来源](https://vidal-lab.github.io/data-code.html) · [公开镜像子集](https://github.com/lipan00123/InHclustering)

| 条件 | Waveguide-HD 拒判 F1 | HDBSCAN 拒判 F1 | Waveguide-HD 前景 ARI | HDBSCAN 前景 ARI |
|---|---:|---:|---:|---:|
| 原轨迹 | — | — | 0.0666 | 0.5405 |
| 20% 独立均匀轨迹 | 0.9073 | 0.8399 | 0.0674 | 0.5378 |
| 20% 跨运动平滑拼接轨迹 | 0.8942 | 0.8399 | 0.0674 | 0.5399 |

上一版均匀注入的 Waveguide-HD 杂点 F1 和前景 ARI 分别为 0.8967 和 0.0689。两段复跑保留同样的诊断。高拒判 F1 与低运动实例 ARI 同时出现。可传播性还随局部采样覆盖、曲率和尺度分离变化，按轴平均点数只能描述粗略密度。

## 运行和扩展

需要 Python、NumPy、SciPy、scikit-learn，以及供 V1 兼容路径编译原生核的 C/C++ 编译器。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
waveguide benchmarks/data/archive/verify_elbow.npz runs/elbow.npz --hd --portable --clean
python3 -m benchmarks._helpers.portable_regression --out replay/portable --workers 4
python3 -m benchmarks._helpers.line_controls --out replay/portable
python3 -m benchmarks._helpers.noise_selfcheck --part pressure --out replay/portable --workers 4
python3 -m benchmarks._helpers.check_interfaces --out replay/portable
python3 -m examples.02_hd_50d_attractors --out replay/dynamics50
python3 -m examples.02_hd_50d_attractors --ambient 20 --out replay/dynamics20
python3 -m benchmarks.run_domain_boundaries --hopkins-dir /path/to/hopkins --out replay/boundaries
```

输出数组 `labels`、`dimensions`、`seed_mask` 与原输入顺序一致。`--force-assignment` 把所有被拒点归入最近的已识别种子标签。`--clean` 关闭背景筛选。`--smooth` 启用受限法向收缩。`--max-rank` 和 `--normal-bound` 可配置认证的最高本征维及已知厚度界。

下例仅调整直弦支撑。可类似替换 `seed_mask` 或 `advance`。`advance` 能读取当前位置、候选、种子位置、步号及局部尺度。在通用路径中，`supports` 接收与输入同维的查询坐标。返回值按查询顺序逐个标记。

```python
from waveguide import RobustDistanceOracle, WaveguideHD

class TightChordOracle(RobustDistanceOracle):
    def supports(self, query, evidence, epsilon):
        return super().supports(query, evidence, 0.90 * epsilon)

engine = WaveguideHD(portable=True, support=TightChordOracle())
output = engine.fit(points, seed=301)
```

逐组 CSV 和历史对照在 `benchmarks/reference/hd/`。复算命令生成逐点标签。Git bundle 保留 V1 基线标签和当前提交。在包含基线标签的检出目录，可用 `git archive v1.0-indexed-reference` 导出索引版。
