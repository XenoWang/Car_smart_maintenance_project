# %% [markdown]
# # 02 · Scania APS：极端不平衡与成本矩阵
#
# 170 个匿名特征和 1 个分类标签，负正样本比为 59:1。每次不必要检查计 10 分，漏检故障计 500 分。
# 本 notebook 回答: 缺失与不平衡有多严重、朴素基准的成本是多少.

# %%
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from smart_maintenance.config import load_config
from smart_maintenance.data.loaders import load_aps_table
from smart_maintenance.data.preprocessing import binarize_target
from smart_maintenance.evaluate.metrics import maintenance_cost

sns.set_theme(style="whitegrid", palette="muted")

# %%
cfg = load_config(["data=scania_aps"])
train = load_aps_table(cfg.data.train_path)
print(f"train: {train.shape}")

# %%
# 类别平衡度
train["class"].value_counts(normalize=True).plot.bar(title="train 类别分布")
plt.show()

# %%
# 列缺失率分布
features = train.drop(columns="class")
miss = features.isna().mean()
print(f"缺失率>50% 的列: {(miss > 0.5).sum()} / {len(miss)}")
miss.hist(bins=50)
plt.title("列缺失率直方图")
plt.show()

# %%
# 朴素基准: 全部预测为负类的成本 (Scania APS 口径)
y = binarize_target(train["class"])
cost, n_fp, n_fn = maintenance_cost(y, np.zeros(len(y), dtype=int))
print(f"全负类基准 → 总成本 {cost:.0f} (漏检 {n_fn} 台故障车, 不必要检查 {n_fp} 次)")

# %%
# 正负类样本的特征分布对比 (抽样若干数值列)
sample_cols = features.select_dtypes("number").columns[:6]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, sample_cols, strict=False):  # 子图数可能多于列数
    sns.kdeplot(data=train, x=col, hue="class", ax=ax, warn_singular=False)
plt.tight_layout()
plt.show()
