# Notebooks

`# %%` 单元格格式的 Python 文件，用 VSCode（Jupyter 扩展）或 PyCharm 直接打开即可交互运行。

| 文件 | 内容 |
|---|---|
| [01_eda_vehicle_maintenance.py](01_eda_vehicle_maintenance.py) | Vehicle Maintenance Data EDA：分布/缺失/目标平衡/相关性 |
| [02_eda_scania_aps.py](02_eda_scania_aps.py) | 只读 Scania APS 训练表，查看类别不平衡与成本矩阵基准 |
| [03_ved_driving_features.py](03_ved_driving_features.py) | VED 驾驶行为特征工程与驾驶评分演示 |
| [04_policy_simulation.py](04_policy_simulation.py) | 推荐策略公式敏感性分析与回测对比 |
| [05_model_experiment.py](05_model_experiment.py) | 会执行训练，计算物流错误数及 APS 官方测试表得分。仅做开发对照时使用[独立实验入口](../README.md#aps-三组特征对照) |

运行前提：已安装依赖（`pip install -e ".[dev,notebook,download]"`）且数据已下载（`smart-maintenance data`）。
