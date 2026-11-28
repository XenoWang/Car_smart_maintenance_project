# %% [markdown]
# # 05 · 分类基线
#
# 此脚本调用 CLI 使用的同一训练流程。各数据集独立保存结果。
# Logistics 的误报、漏报只用于其二分类任务。
# APS 的官方测试集曾用于历史探索，只在训练集折外概率上选阈值后评估。
# 在获准训练时执行所需的数据集单元。

# %%
from smart_maintenance.config import load_config
from smart_maintenance.pipeline import run

# %%
logistics_metrics = run(load_config(["data=logistics"]))
print(logistics_metrics)

# %%
aps_metrics = run(load_config(["data=scania_aps"]))
print(aps_metrics)
