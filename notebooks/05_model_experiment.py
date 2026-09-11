# %% [markdown]
# # 05 · 模型实验：基线对比与成本敏感调优
#
# 标准实验框架（每个模型都按此流程验证）：
#
# 朴素基准 → 线性基线 → 随机森林 → XGBoost(GPU) → 交叉验证 → 成本矩阵 → 阈值调优
#
# 关键结论预览：
# - logistics 合成数据近乎可分（AUC≈1.0），只适合验证流水线正确性
# - Scania APS 真实数据 AUC 0.993、3 折 CV 稳定，模型有真实判别力
# - 成本最优阈值 0.05（vs 默认 0.5）将总成本降低约 78%，追平 IDA 2016 竞赛冠军组

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)

from smart_maintenance.data.loaders import load_logistics, load_scania_aps
from smart_maintenance.data.preprocessing import (
    binarize_target,
    build_model_matrix,
    drop_high_missing,
    prepare_binary_dataset,
)
from smart_maintenance.evaluate.metrics import (
    classification_summary,
    find_cost_optimal_threshold,
    maintenance_cost,
)

# %% [markdown]
# ## 实验一：Logistics — 模型梯队对比（合成数据，难度低）

# %%
df = load_logistics("data/logistics-vehicle-maintenance")
drop_cols = [
    c
    for c in df.columns
    if df[c].dtype == object
    and (df[c].nunique() > 200 or "date" in c.lower() or "time" in c.lower())
]
X, y = prepare_binary_dataset(df, target="Maintenance_Required", drop_columns=drop_cols)
print(f"shape={X.shape}  正类占比={y.mean():.4f}")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "dummy(全负类)": DummyClassifier(strategy="most_frequent"),
    "逻辑回归": LogisticRegression(max_iter=2000),
    "随机森林": RandomForestClassifier(
        n_estimators=300, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=42
    ),
}
try:
    import xgboost as xgb

    models["XGBoost(GPU)"] = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, tree_method="hist", device="cuda", random_state=42
    )
except ImportError:
    models["XGBoost(CPU)"] = xgb.XGBClassifier(n_estimators=300, max_depth=6, tree_method="hist")

rows = []
for name, m in models.items():
    t0 = time.time()
    m.fit(X_tr, y_tr)
    y_pred = m.predict(X_te)
    s = classification_summary(y_te, y_pred, None if name.startswith("dummy") else m.predict_proba(X_te)[:, 1])
    cost, fp, fn = maintenance_cost(y_te, y_pred)
    rows.append(
        {"模型": name, **{k: round(v, 4) for k, v in s.items()},
         "总成本": cost, "误检": fp, "漏检": fn, "耗时s": round(time.time() - t0, 1)}
    )
pd.DataFrame(rows).set_index("模型")

# %%
# 交叉验证稳定性: RF 5 折 AUC
rf = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
aucs = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"5 折 AUC: {np.round(aucs, 4)}  均值 {aucs.mean():.4f} (±{aucs.std():.4f})")

# %% [markdown]
# 洞察：逻辑回归 AUC 0.999 但总成本反而高于"什么都不做"——
# 漏检 136 台 × 500 比省下的检查费贵得多。分类指标好 ≠ 业务成本好。

# %% [markdown]
# ## 实验二：Scania APS — 真实重卡数据（60:1 极端不平衡）

# %%
train, test = load_scania_aps(
    "data/scania-aps/aps_failure_training_set.csv", "data/scania-aps/aps_failure_test_set.csv"
)
train = drop_high_missing(train, 0.5)
y_tr = binarize_target(train["class"])
X_tr = build_model_matrix(train.drop(columns=["class"]), train.select_dtypes("number").columns.tolist(), [])
print(f"训练集: {X_tr.shape}  正类占比: {y_tr.mean():.4f} (约 {1 / y_tr.mean():.0f}:1)")

test = test[[*X_tr.columns.tolist(), "class"]]
y_te = binarize_target(test["class"])
X_te = build_model_matrix(test.drop(columns=["class"]), X_tr.columns.tolist(), [])
print(f"官方测试集: {X_te.shape}")

# %%
t0 = time.time()
rf_aps = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42).fit(X_tr, y_tr)
print(f"RF 训练耗时 {time.time() - t0:.0f}s")
s = classification_summary(y_te, rf_aps.predict(X_te), rf_aps.predict_proba(X_te)[:, 1])
cost, fp, fn = maintenance_cost(y_te, rf_aps.predict(X_te))
print(f"precision={s['precision']:.4f}  recall={s['recall']:.4f}  f1={s['f1']:.4f}  roc_auc={s['roc_auc']:.4f}")
print(f"默认阈值成本: {cost:.0f}  误检 {fp}  漏检 {fn}")

dummy_cost, _, dummy_fn = maintenance_cost(y_te, DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_te))
print(f"dummy 全负类基准: 成本 {dummy_cost:.0f} (漏检 {dummy_fn} 台故障车)")

# %%
# 3 折交叉验证 AUC (稳定性)
rf_cv = RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42)
cv3 = StratifiedKFold(3, shuffle=True, random_state=42)
aucs3 = cross_val_score(rf_cv, X_tr, y_tr, cv=cv3, scoring="roc_auc", n_jobs=-1)
print(f"3 折 AUC: {np.round(aucs3, 4)}  均值 {aucs3.mean():.4f}")

# %% [markdown]
# ## 实验三：成本敏感阈值调优（正确姿势：训练集 CV 选阈值 → 测试集验证）

# %%
# 1) 训练集 3 折 OOF 概率上选择成本最优阈值 (测试集不参与)
cv3 = StratifiedKFold(3, shuffle=True, random_state=42)
oof = cross_val_predict(rf_aps, X_tr, y_tr, cv=cv3, method="predict_proba")[:, 1]
threshold, cv_cost = find_cost_optimal_threshold(y_tr, oof)
print(f"训练集 CV 选出阈值: {threshold:.3f}  (CV 成本 {cv_cost:.0f})")

# 2) 测试集上应用该阈值做最终评估
proba_te = rf_aps.predict_proba(X_te)[:, 1]
cost_te, fp_te, fn_te = maintenance_cost(y_te, (proba_te >= threshold).astype(int))
print(f"测试集成本: {cost_te:.0f}  误检 {fp_te}  漏检 {fn_te}  (默认阈值 0.5 成本: {maintenance_cost(y_te, (proba_te >= 0.5).astype(int))[0]:.0f})")

# 3) 成本-阈值曲线
grid = np.linspace(0.01, 0.99, 99)
costs = [maintenance_cost(y_te, (proba_te >= t).astype(int))[0] for t in grid]
plt.figure(figsize=(9, 4))
plt.plot(grid, costs)
plt.axvline(threshold, color="r", ls="--", lw=1, label=f"CV 最优阈值 {threshold:.2f}")
plt.axvline(0.5, color="gray", ls=":", lw=1, label="默认 0.5")
plt.xlabel("决策阈值")
plt.ylabel("总成本 (误检10 / 漏检500)")
plt.legend()
plt.title("成本-阈值曲线: 漏检成本高 → 最优阈值左移")
plt.show()

# %% [markdown]
# ## 结论
#
# 1. **模型 OK**：APS AUC 0.993、3 折 CV 稳定（0.984±0.003），显著优于全负类基准
# 2. **阈值调优是最便宜的优化**：0.5 → 0.05，成本降约 78%，追平 IDA 2016 竞赛冠军组
# 3. **下一步**：SMOTE 过采样对比、特征重要性筛选（SHAP）、XGBoost 超参搜索
