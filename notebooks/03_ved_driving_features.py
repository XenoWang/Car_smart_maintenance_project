# %% [markdown]
# # 03 · VED 驾驶行为特征工程与评分演示
#
# 383 辆车 OBD 自然驾驶数据 → 行程级聚合 (急加速/急减速/冷启动/怠速) → 车辆级特征
# → 磨损指数 (领域规则) → 岭回归驾驶评分 (0-1, 越高越温和).

# %%
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from smart_maintenance.config import load_config
from smart_maintenance.data.features import build_driving_features
from smart_maintenance.data.loaders import load_ved_dynamic, ved_trip_samples
from smart_maintenance.models.driving_score import DrivingScoreModel

sns.set_theme(style="whitegrid", palette="muted")

# %%
# 先读两周数据快速验证 (全量为一年 × 383 车, 内存较大)
cfg = load_config(["data=ved", "model=driving_score"])
ved = load_ved_dynamic(cfg.data.dynamic_dir, weeks=2)
print(f"shape: {ved.shape}")
ved.head()

# %%
# 单次行程速度曲线
sample = ved[(ved.VehId == ved.VehId.iloc[0]) & (ved.Trip == ved.Trip.iloc[0])]
plt.plot(sample["Timestamp(ms)"], sample["Vehicle Speed[km/h]"])
plt.title("示例行程速度曲线")
plt.xlabel("时间 (ms)")
plt.ylabel("速度 (km/h)")
plt.show()

# %%
# 统一列名 → 行为特征工程
trips = ved_trip_samples(ved)
features = build_driving_features(trips)
# 不给没有有效里程或缺少发动机信号的车辆评分。
feats = features.dropna()
print(f"因观测不足未评分的车辆数: {len(features) - len(feats)}")
print(f"车辆级特征: {feats.shape}")
feats.describe().T

# %%
# 磨损指数 + 岭回归评分
model = DrivingScoreModel(alpha=cfg.model.alpha, random_state=cfg.model.random_state).fit(feats)
scores = model.score(feats)
plt.hist(scores, bins=30)
plt.title("车辆使用评分分布 (0-1, 越高越温和)")
plt.show()

# %%
# 岭回归系数 (标准化后) — 评分可解释性
pd.Series(model.model.coef_, index=feats.columns).sort_values().plot.barh(figsize=(6, 5))
plt.title("岭回归系数")
plt.show()
