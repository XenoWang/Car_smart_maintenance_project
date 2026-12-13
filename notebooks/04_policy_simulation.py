# %% [markdown]
# # 04 · 动态推荐策略仿真
#
# 核心公式: `T = T_base × clamp(1 + β·(s − s̄), 0.7, 1.3)`
# 本 notebook: 调节系数敏感性分析 + 基准周期 vs 个性化策略的回测对比.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from smart_maintenance.evaluate.backtest import run_backtest
from smart_maintenance.recommend.policy import (
    DEFAULT_SCHEDULES,
    PolicyConfig,
    adjustment_factor,
    build_recommendation_table,
)

sns.set_theme(style="whitegrid", palette="muted")
policy = PolicyConfig()

# %%
# 调节系数热力图: 驾驶评分 × 模块敏感度
scores = np.linspace(0, 1, 50)
betas = np.linspace(0, 1.2, 50)
grid = np.array(
    [[adjustment_factor(b, s, policy.population_mean_score) for s in scores] for b in betas]
)
ax = sns.heatmap(grid, cmap="RdBu_r", center=1.0, xticklabels=False, yticklabels=False)
ax.set(xlabel="驾驶评分 s (→温和)", ylabel="模块敏感度 β", title="调节系数 clamp(1+β·(s−s̄), 0.7, 1.3)")
plt.show()

# %%
# 三档评分 × 全模块周期对照表
table = build_recommendation_table(DEFAULT_SCHEDULES, [0.2, 0.5, 0.8], policy)
table.pivot(index="module", columns="score", values="adjusted_km")

# %%
# 各模块调节系数 (安全件恒 ≤ 1)
piv = table.pivot(index="module", columns="score", values="factor")
piv.plot.bar(figsize=(10, 5))
plt.axhline(1.0, color="k", ls="--", lw=1)
plt.title("各模块调节系数 (安全件不延长)")
plt.show()

# %%
# 合成历史回放，使用观察期开始前固定的每车评分。
scores_by_veh = pd.Series({"v0": 0.2, "v1": 0.5, "v2": 0.8})
rows = []
for vid in scores_by_veh.index:
    for j, sched in enumerate(DEFAULT_SCHEDULES):
        for k in range(2):
            rows.append(
                {
                    "vehicle_id": vid,
                    "module": sched.module,
                    "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=90 * (j + k)),
                    "odometer": float((j + k + 1) * 8000),
                    "is_breakdown": int((j + k) % 5 == 0),
                }
            )
history = pd.DataFrame(rows)
result = run_backtest(history, DEFAULT_SCHEDULES, scores_by_veh, policy)
pd.Series(result.to_dict(), name="value").to_frame()

# %%
print(
    "n_services_* 和 n_breakdowns_* 分别统计各规则下已到期的历史保养和故障。"
    "cost_saving 是基准罚分减演示罚分。同一次故障可能仅因周期延长就不再计分，"
    "分差不能证明故障减少或实际费用下降。"
)
