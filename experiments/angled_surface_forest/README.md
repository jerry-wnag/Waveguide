# Angled-surface forest feasibility experiment

这是独立实验分支上的研究记录；当前原型未通过整云分离筛查。

- [预先记录的假设与协议](HYPOTHESIS.md)
- [完整结果和决定](REPORT.md)
- [路径条件化原型](prototype.py)
- [固定数据与指标](data_metrics.py)
- [240次主实验](results/evaluation/cases.csv)
- [按角度汇总](results/evaluation/angle_comparison.csv)
- [精确输入和预测](results/evaluation/evidence.npz)
- [路径/回归/并行证据包](results/diagnostics_and_controls.zip)

冻结版已有多起点并行；本轮新增的是H1路径条件化切空间，未实现H2新增跨路径共享。主实验平均ARI为0.284730→0.253582，24例改善、56例退化；这些结果不支持用当前原型替代冻结版。

重现命令、计算预算限制和源码提交见报告。所有实验独立保存在本目录，发布引擎不改动。
