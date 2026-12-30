# %% [markdown]
# # 01 · Vehicle Maintenance Data 探索性分析
#
# 数据源: Kaggle Vehicle Maintenance Data (20 列, 目标 `Need_Maintenance`)
# 本 notebook 回答: 数据长什么样、缺什么、目标是否平衡、哪些特征与保养需求相关.

# %%
import math

import matplotlib.pyplot as plt
import seaborn as sns

from smart_maintenance.config import load_config
from smart_maintenance.data.loaders import VEHICLE_TARGET, load_vehicle_maintenance
from smart_maintenance.data.preprocessing import report_missing, validated_drop_columns

# %%
cfg = load_config(["data=vehicle_maintenance"])
excluded = validated_drop_columns(cfg.data.drop_columns)
df = load_vehicle_maintenance(cfg.data.path, target=cfg.data.target)
sns.set_theme(style="whitegrid", palette="muted")
print(f"shape: {df.shape}")
df.head()

# %%
# 字段类型总览
df.dtypes

# %%
# 目标分布 (是否平衡)
ax = sns.countplot(data=df, x=cfg.data.target)
for c in ax.containers:
    ax.bar_label(c)
plt.title(f"{cfg.data.target} 分布")
plt.show()

# %%
# 缺失率 (降序)
report_missing(df).head(10)

# %%
# 数值特征分布 (按目标分组)
predictors = df.drop(columns=[cfg.data.target, VEHICLE_TARGET, *excluded], errors="ignore")
num_cols = predictors.select_dtypes("number").columns
fig, axes = plt.subplots(max(1, math.ceil(len(num_cols) / 4)), 4, figsize=(16, 10))
for ax, col in zip(axes.flat, num_cols, strict=False):  # 子图数可能多于列数
    sns.histplot(data=df, x=col, hue=cfg.data.target, ax=ax, kde=True)
plt.tight_layout()
plt.show()

# %%
# 类别特征与目标的关系
cat_cols = predictors.select_dtypes(exclude="number").columns
fig, axes = plt.subplots(max(1, math.ceil(len(cat_cols) / 4)), 4, figsize=(16, 8))
for ax, col in zip(axes.flat, cat_cols, strict=False):  # 子图数可能多于列数
    sns.countplot(data=df, x=col, hue=cfg.data.target, ax=ax)
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

# %%
# 数值特征相关性
if len(num_cols):
    plt.figure(figsize=(10, 8))
    sns.heatmap(predictors[num_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("数值特征相关性")
    plt.show()
