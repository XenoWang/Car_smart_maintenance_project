# %% [markdown]
# # 03 · VED 驾驶行为特征工程与评分演示
#
# 383 辆车 OBD 自然驾驶数据 → 行程级聚合 (急加速/急减速/冷启动/怠速) → 车辆级特征
# → 磨损指数 (领域规则) → 岭回归驾驶评分 (0-1, 越高越温和).

# %%
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from smart_maintenance.data.features import build_driving_features
from smart_maintenance.data.loaders import load_ved_dynamic
from smart_maintenance.models.driving_score import DrivingScoreModel

sns.set_theme(style="whitegrid", palette="muted")

# %%
# 先读两周数据快速验证 (全量为一年 × 383 车, 内存较大)
ved = load_ved_dynamic("data/VED/DynamicData", weeks=2)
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
trips = ved.rename(
    columns={
        "Vehicle Speed[km/h]": "speed_kmh",
        "Engine RPM[RPM]": "rpm",
        "Absolute Load[%]": "load",
        "Outside Air Temperature[DegC]": "ambient_temp",
    }
)
trips["t"] = trips.groupby(["VehId", "Trip"], sort=False).cumcount()
feats = build_driving_features(trips, dt_s=1.0)
print(f"车辆级特征: {feats.shape}")
feats.describe().T

# %%
# 磨损指数 + 岭回归评分
model = DrivingScoreModel(alpha=1.0).fit(feats)
scores = model.score(feats)
plt.hist(scores, bins=30)
plt.title("驾驶评分分布 (0-1, 越高越温和)")
plt.show()

# %%
# 岭回归系数 (标准化后) — 评分可解释性
pd.Series(model.model.coef_, index=feats.columns).sort_values().plot.barh(figsize=(6, 5))
plt.title("岭回归系数")
plt.show()
