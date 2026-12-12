# Waveguide-HD 实测高维科学数据

固定提交 62be5d989e3d39d7dfb66fef8896d19f55ea1706。主实验共 69 个真实输入矩阵及 3 个合成对照，部分矩阵来自同一原始记录的不同预处理。每个矩阵上拟合 6 种配置。不得把它们解释成 69 个独立数据集。运行环境为 Linux、Python 3.12、NumPy 2.3.5、SciPy 1.17.0、scikit-learn 1.8.0、pandas 2.2.3、openpyxl。运行 bash source.sh 可重建。保留 pred 时 run.py 跳过已有拟合，全量重跑前将 pred、id 文件夹移走。大型原始数据请按来源许可单独获取，索引、摘要及哈希随包提供。

## 数据

- UCI Daily and Sports Activities，8 人分开聚类。DS19 为 19 项活动各自第 1 个 5 秒片段，DS9 为编号 9–17 每项第 1、21、41 片段。Cycle 为编号 12、15、17 的跑步、卧式骑行、划船，各取前 6 段共 30 秒。Lowpass 先对各记录做 4 Hz 四阶 Butterworth 双向滤波。所有 45 通道在每个输入内按列做 z 标准化，拟合不接收顺序或时间戳。滤波是知道记录边界的附加分析。
- MSR Action3D，10 人分开。每帧 20 个关节，每个关节只用 XYZ，删除全帧坐标为零的帧。MSR 使用原始相机坐标，Pose 每帧减去关节质心。按动作类别与具体采集片段分别评分。源仓库见 source.sh。
- UCI Human Activity Recognition Using Smartphones，官方 test 集 2947×561，保留提供的特征。所有测试参与者合在一起，真值是 6 类活动。
- CMU Graphics Lab 动捕的 EntVista 去抖及足部修正 BVH 版本，https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean 。选该版本中有至少 3 段的全部 16 名受试者，59 段中 47 段为 120 fps，12 段为 60 fps。每段取中央最多 480 帧，剔除根平移与根旋转，余下 90 个关节角用正余弦表示，得到 180 维。按人聚类。真值为原始片段 ID，同一动作的不同记录也要分开。此任务衡量轨迹恢复，不能等同于动作识别。The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
- Sim 是原库带 30% 杂波的 50 维合成对照，全部点参与拟合、只在真实前景上评分。真实数据都用全部保留点评分。聚类前用固定随机排列打乱真实输入。三项周期运动和 CMU 为补充探索，未用它们调参。

## 方法与评分

WG 为冻结 portable 的默认配置，Smooth 为仓库动力学示例使用的法向平滑配置。二者保持最大秩 4。HDBSCAN 的最小簇与样本数为 8。WG 和 HDBSCAN 的拒绝点均按最近前景补标，补标比例单列。因本次要求全标签，合成对照中 HDBSCAN 与原示例保留拒绝标签的分数可能不同。PCA 与 SMCE 为库内局部 PCA 加谱聚类、SMCE-local；自动选择簇数时将谱搜索上限从 12 放宽到 32。只有 KMeans 给定正确 K。组内按人等权，手机为一个合并输入。主分数为 ARI；IoU 为匈牙利一对一匹配后按真值类等权平均，未配对类计零。重复片段用 track_ARI 另记。误并是预测同簇点对中异类占比，漏并是真实同类点对中异簇占比。

## 几何与消融

局部几何估计不使用 WG 的维数输出。先去除完全重复坐标，TWO-NN 为 1/mean(log(r2/r1))。局部参与率 PR 为 (Σλ)²/Σλ²，d90 为局部解释 90% 方差所需主成分数。后两项从最多 512 个点的自身加 16 近邻取中位数，再跨人平均。时间相关样本并不满足独立均匀采样假设，CMU 各帧的前后近邻距离可能很接近，TWO-NN 与协方差结果差异很大，不应把这些量当作已知维数。knn12_purity 为同类邻居比例，标签仅用于事后诊断。

probe.py 在三项周期运动上补跑关闭预筛的 32 次拟合，并提供无向 12 近邻图连通分量诊断。graph.py 为 CMU 的 12 近邻对照。continuity.py 通过原序号恢复帧顺序，逐人统计片段内部相邻帧簇标签变更率，排除片段间边界。运行 python continuity.py 生成对应表格。scores_full.csv 为主结果明细，summary_full.csv 为汇总，ablation.csv 为消融；pred 和 ablation 仅保存预测，不含原始坐标。各组重叠，不进行跨组显著性推断。
