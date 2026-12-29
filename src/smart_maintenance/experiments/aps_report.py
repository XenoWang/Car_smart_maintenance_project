"""APS 配对成本分析和离线报告。评估阶段不重新搜索阈值。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import average_precision_score, precision_recall_curve

from smart_maintenance.evaluate.metrics import classification_summary, maintenance_cost
from smart_maintenance.experiments.aps_budget import choose_budget_threshold
from smart_maintenance.utils.io import atomic_output, save_json

VARIANTS = ("A0", "A1", "A2")
FoldRecords = dict[tuple[str, int], tuple[pd.DataFrame, dict[str, Any]]]


def variants_for(options: DictConfig) -> tuple[str, ...]:
    enabled = options.get("include_a3", False)
    if not isinstance(enabled, bool):
        raise ValueError("include_a3 必须是布尔值")
    boost = options.get("boost", False)
    if not isinstance(boost, bool) or (enabled and boost):
        raise ValueError("boost 必须为布尔值且不能与 include_a3 同时启用")
    if boost:
        return ("A0", "A2", "B0", "B1")
    return (*VARIANTS, "A3") if enabled else VARIANTS


def error_counts(table: pd.DataFrame) -> dict[str, int]:
    if table.empty:
        return {"rows": 0, "fp": 0, "fn": 0, "cost": 0}
    cost, fp, fn = maintenance_cost(table["label"], table["prediction"], 10, 500)
    return {"rows": len(table), "fp": fp, "fn": fn, "cost": int(cost)}


def _rates(table: pd.DataFrame, counts: dict[str, int]) -> dict[str, float | int | None]:
    positive = int(table["label"].sum())
    negative = len(table) - positive
    return {
        "positive": positive,
        "negative": negative,
        "fn_rate": counts["fn"] / positive if positive else None,
        "fp_rate": counts["fp"] / negative if negative else None,
    }


def scores(table: pd.DataFrame, high_missing: float) -> dict[str, Any]:
    if (
        isinstance(high_missing, bool)
        or not isinstance(high_missing, (int, float))
        or not 0 <= high_missing <= 1
        or table["missing_fraction"].isna().any()
        or not table["missing_fraction"].between(0, 1).all()
    ):
        raise ValueError("分层阈值和逐行缺失率必须是 [0, 1] 内的有限数")
    if set(table["label"]) != {0, 1} or not table["probability"].between(0, 1).all():
        raise ValueError("评估需要两个类别和有效的预测概率")
    counts = error_counts(table)
    high = table["missing_fraction"] >= high_missing
    high_rows, low_rows = table[high], table[~high]
    high_counts, low_counts = error_counts(high_rows), error_counts(low_rows)
    return {
        **counts,
        "cost_per_10000": counts["cost"] * 10000 / len(table),
        **classification_summary(table["label"], table["prediction"], table["probability"]),
        "average_precision": float(average_precision_score(table["label"], table["probability"])),
        "high_missing": high_counts,
        "low_missing": low_counts,
        "high_missing_rates": _rates(high_rows, high_counts),
        "low_missing_rates": _rates(low_rows, low_counts),
    }


def paired_comparison(
    baseline: pd.DataFrame, candidate: pd.DataFrame, options: DictConfig, seed: int
) -> dict[str, Any]:
    """在真实类别内配对重采样，保留每条样本在两个方案的联合错误状态。"""
    keys = ["row_id", "fold", "label"]
    if not baseline["row_id"].is_unique or not baseline[keys].equals(candidate[keys]):
        raise ValueError("两组外层预测的样本、折号和标签必须逐行一致且不重复")
    reference, current = error_counts(baseline), error_counts(candidate)
    truth = baseline["label"].to_numpy()
    if set(truth) != {0, 1}:
        raise ValueError("分层重采样需要正负两类")
    delta = (candidate["prediction"].to_numpy() != truth).astype(int)
    delta -= (baseline["prediction"].to_numpy() != truth).astype(int)
    rng = np.random.default_rng(seed)
    totals = np.zeros(options.bootstrap_samples, dtype=np.int64)
    for label, weight in ((0, 10), (1, 500)):
        # 每条记录的错误差只有 -1、0、1，抽三种差值的次数等价于逐行有放回抽样。
        changes = delta[truth == label]
        frequencies = np.bincount(changes + 1, minlength=3) / len(changes)
        draws = rng.multinomial(len(changes), frequencies, size=len(totals))
        totals += weight * (draws[:, 2] - draws[:, 0])
    tail = (1 - options.confidence) / 2
    low, high = np.quantile(totals, [tail, 1 - tail]).tolist()
    fold_delta = {}
    for fold in sorted(baseline["fold"].unique()):
        rows = baseline["fold"] == fold
        fold_delta[str(fold)] = (
            error_counts(candidate[rows])["cost"] - error_counts(baseline[rows])["cost"]
        )
    wins = sum(diff < 0 for diff in fold_delta.values())
    diff = current["cost"] - reference["cost"]
    if diff >= 0:
        status = "no_improvement"
    elif current["fn"] > reference["fn"]:
        status = "manual_review"
    elif wins < options.min_winning_folds or high >= 0:
        status = "inconclusive"
    else:
        status = "eligible"
    return {
        "cost_delta": diff,
        "cost_delta_pct": 100 * diff / reference["cost"] if reference["cost"] else None,
        "fp_delta": current["fp"] - reference["fp"],
        "fn_delta": current["fn"] - reference["fn"],
        "corrected_fn": int(np.count_nonzero((truth == 1) & (delta == -1))),
        "introduced_fn": int(np.count_nonzero((truth == 1) & (delta == 1))),
        "corrected_fp": int(np.count_nonzero((truth == 0) & (delta == -1))),
        "introduced_fp": int(np.count_nonzero((truth == 0) & (delta == 1))),
        "winning_folds": wins,
        "fold_cost_deltas": fold_delta,
        "paired_cost_interval": [low, high],
        "status": status,
    }


def _limited_comparison(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    reference_folds: list[dict[str, Any]],
    candidate_folds: list[dict[str, Any]],
    options: DictConfig,
    seed: int,
) -> dict[str, Any]:
    # 所有折先用内层信息固定阈值，完成后才看外层错误数。
    choices = [
        choose_budget_threshold(ref["_inner_oof"], trial["_inner_oof"], ref["threshold"])
        for ref, trial in zip(reference_folds, candidate_folds, strict=True)
    ]
    if any(item["threshold"] is None for item in choices):
        return {"folds": choices, "feasible": False, "within_limits": False}
    thresholds = {fold: item["threshold"] for fold, item in enumerate(choices, 1)}
    limited = candidate.copy()
    limited["threshold"] = limited["fold"].map(thresholds)
    if limited["threshold"].isna().any():
        raise ValueError("限误报阈值缺少对应的外层折")
    limited["prediction"] = (limited["probability"] >= limited["threshold"]).astype(int)
    paired = paired_comparison(baseline, limited, options, seed)
    within_limits = paired["fp_delta"] <= 0 and paired["fn_delta"] <= 0
    if not within_limits and paired["status"] == "eligible":
        paired["status"] = "over_budget"
    for fold, choice in enumerate(choices, 1):
        choice["outer"] = error_counts(limited[limited["fold"] == fold])
    return {
        "folds": choices,
        "feasible": True,
        "within_limits": within_limits,
        "against_a2": paired,
        **scores(limited, options.high_missing_fraction),
    }


def summarize(
    tables: dict[str, pd.DataFrame],
    results: dict[str, list[dict[str, Any]]],
    options: DictConfig,
    seed: int,
) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    variants = variants_for(options)
    for name in variants:
        table, folds = tables[name], results[name]
        if not np.array_equal(table["row_id"], np.arange(options.expected_train_rows)):
            raise ValueError("外层验证的原始行号有遗漏或重复")
        if len(folds) != options.outer_folds or not all(row["roundtrip"] for row in folds):
            raise ValueError("外层折不完整或模型往返失败")
        thresholds = [row["threshold"] for row in folds]
        groups[name] = {
            **scores(table, options.high_missing_fraction),
            "thresholds": thresholds,
            "threshold_std": float(np.std(thresholds)),
            "fold_costs": [row["metrics"]["cost"] for row in folds],
            "fold_average_precision": [row["metrics"]["average_precision"] for row in folds],
            "mean_selected": float(np.mean([len(row["features"]["selected"]) for row in folds])),
            "added_generated": [len(row["features"]["generated"]) for row in folds],
            "added_selected": [len(row["features"]["selected_added"]) for row in folds],
            "mean_fit_seconds": float(np.mean([row["fit_seconds"] for row in folds])),
            "peak_traced_bytes": max(row["peak_traced_bytes"] for row in folds),
            "mean_model_bytes": float(np.mean([row["model_bytes"] for row in folds])),
        }
        if name != "A0":
            paired = paired_comparison(tables["A0"], table, options, seed)
            if name == "A3":
                additions = [row["features"]["selected_added"] for row in folds]
                indicators = [
                    sum(col.startswith("numeric__missingindicator_") for col in selected)
                    for selected in additions
                ]
                histograms = [
                    len(selected) - markers
                    for selected, markers in zip(additions, indicators, strict=True)
                ]
                groups[name]["selected_indicators"] = indicators
                groups[name]["selected_histograms"] = histograms
                if (
                    not any(i and h for i, h in zip(indicators, histograms, strict=True))
                    and paired["status"] != "manual_review"
                ):
                    paired["status"] = "incomplete_combination"
            lost_columns = []
            for base, trial in zip(results["A0"], folds, strict=True):
                lost_columns.append(
                    sorted(set(base["features"]["selected"]) - set(trial["features"]["selected"]))
                )
            paired["baseline_features_removed_by_fold"] = lost_columns
            if name in ("B0", "B1"):
                for base_fold, trial_fold in zip(results["A0"], folds, strict=True):
                    if (
                        base_fold["features"] != trial_fold["features"]
                        or base_fold["inner_features"] != trial_fold["inner_features"]
                    ):
                        raise ValueError("提升树与基线的折内特征选择不一致")
                ok = (
                    groups[name]["fp"] <= groups["A2"]["fp"]
                    and groups[name]["fn"] <= groups["A2"]["fn"]
                )
                groups[name]["within_limits"] = ok
                if not ok and paired["status"] == "eligible":
                    paired["status"] = "over_budget"
                groups[name]["limited"] = _limited_comparison(
                    tables["A2"], table, results["A2"], folds, options, seed
                )
            elif not any(groups[name]["added_selected"]) and paired["status"] != "manual_review":
                paired["status"] = "no_added_features"
            groups[name]["comparison"] = paired
    eligible = [name for name in variants[1:] if groups[name]["comparison"]["status"] == "eligible"]
    eligible.sort(key=lambda name: (groups[name]["cost"], groups[name]["fn"], name))
    if "A3" in groups:
        # 只在所有折外预测完成后按同一行号回看，子集不参与拟合或选阈值。
        positives = tables["A0"]["label"].eq(1)
        votes = sum(tables[name]["prediction"].to_numpy(dtype=int) for name in VARIANTS)
        missed = positives & (votes == 0)
        detected = tables["A3"]["prediction"].eq(1)
        groups["A3"]["common_misses"] = {
            "count": int(missed.sum()),
            "recovered": int((missed & detected).sum()),
            "remaining": int((missed & ~detected).sum()),
            "new_vs_all": int((positives & (votes == len(VARIANTS)) & ~detected).sum()),
        }
    return {
        "stage": "nested_training_only",
        "groups": groups,
        "eligible": eligible,
        "recommended": eligible[0] if eligible else "A0",
        "outer_folds": options.outer_folds,
        "min_winning_folds": options.min_winning_folds,
        "confidence": options.confidence,
        "bootstrap_samples": options.bootstrap_samples,
        "high_missing_fraction": options.high_missing_fraction,
    }


def _precision_recall_plot(
    directory: Path, records: FoldRecords, outer_folds: int, variants: tuple[str, ...]
) -> None:
    """各折单独画曲线，只标出内层已确定的决策点，绝不据外层曲线重新选阈值。"""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4.4 * len(variants), 5), layout="constrained")
    axes = fig.subplots(1, len(variants), sharey=True)
    for name, axis in zip(variants, axes, strict=True):
        for fold in range(1, outer_folds + 1):
            table, info = records[name, fold]
            metrics = info["metrics"]
            precision, recall, _ = precision_recall_curve(table["label"], table["probability"])
            color = f"C{(fold - 1) % 10}"
            axis.step(
                recall,
                precision,
                where="post",
                color=color,
                lw=1.3,
                alpha=0.85,
                label=f"Fold {fold}   AP {metrics['average_precision']:.3f}",
            )
            if table["prediction"].any():
                axis.scatter(
                    metrics["recall"],
                    metrics["precision"],
                    s=38,
                    color=color,
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=4,
                )
        axis.set(title=name, xlabel="Recall", xlim=(-0.01, 1.01), ylim=(-0.015, 1.025))
        axis.grid(alpha=0.2)
        axis.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, fontsize=8, frameon=False
        )
    axes[0].set_ylabel("Precision")
    fig.suptitle("Held-out precision and recall  |  Dots mark decisions fixed on inner folds")
    with atomic_output(directory / "precision_recall.png") as path:
        fig.savefig(path, dpi=150)


def _percent(rate: float | None) -> str:
    return "无样本" if rate is None else f"{rate:.2%}"


def write_report(directory: Path, summary: dict[str, Any], records: FoldRecords) -> None:
    from matplotlib.figure import Figure

    groups = summary["groups"]
    variants = tuple(groups)
    boost = "B0" in groups
    lines = [
        "# APS 训练集嵌套交叉验证",
        "",
        f"主比较建议保留或进一步验证 **{summary['recommended']}**。未读取官方测试集，未切换默认模型。",
        f"{len(variants)} 组均完成 {summary['outer_folds']} 折，每组覆盖 {groups['A0']['rows']} 条训练样本。"
        "已核验逐行预测、阈值和折指标。完整报告须与同目录的 `complete.json` 一同使用。",
        "",
        "| 组别 | FP | FN | 总分 | 每万条 | 精确率 | 召回率 | AP | ROC-AUC | 阈值标准差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in groups.items():
        lines.append(
            f"| {name} | {group['fp']} | {group['fn']} | {group['cost']} | "
            f"{group['cost_per_10000']:.2f} | {group['precision']:.4f} | {group['recall']:.4f} | "
            f"{group['average_precision']:.4f} | {group['roc_auc']:.4f} | {group['threshold_std']:.4f} |"
        )
    lines += [
        "",
        "| 组别 | 各折阈值 | 平均入选列数 | 新增列入选数（各折） | 平均拟合秒数 | 跟踪峰值 MiB | 平均模型 MiB |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for name, group in groups.items():
        thresholds = ", ".join(f"{x:.4g}" for x in group["thresholds"])
        lines.append(
            f"| {name} | {thresholds} | {group['mean_selected']:.1f} | {group['added_selected']} | "
            f"{group['mean_fit_seconds']:.2f} | {group['peak_traced_bytes'] / 2**20:.1f} | "
            f"{group['mean_model_bytes'] / 2**20:.3f} |"
        )
    lines += [
        "",
        "拟合时间含每个外层折的内层拟合及外层重训。峰值为该组各折中最大的 Python 可跟踪分配量，"
        "进程累计驻留峰值另见各折记录，两者不可混用。",
        "",
        "## 逐折成本",
        "",
        "每折成本按 10 × FP + 500 × FN 计算。差值为候选减 A0，负数表示改善，零分差不计胜。",
        "",
        "| 外层折 | A0 |" + "".join(f" {name} | {name} − A0 |" for name in variants[1:]),
        "|" + "---:|" * (2 * len(variants)),
    ]
    for index, base in enumerate(groups["A0"]["fold_costs"]):
        costs = (groups[name]["fold_costs"][index] for name in variants[1:])
        lines.append(
            f"| {index + 1} | {base} |" + "".join(f" {cost} | {cost - base:+d} |" for cost in costs)
        )
    if "A3" in groups:
        trial = groups["A3"]
        missed = trial["common_misses"]
        lines += [
            "",
            "## A3 组合诊断",
            "",
            f"前三组共同漏报 {missed['count']} 条，A3 检出 {missed['recovered']} 条，"
            f"仍漏报 {missed['remaining']} 条。前三组均检出但 A3 漏报 {missed['new_vs_all']} 条。",
            "",
            f"各折入选的原始缺失标记数为 {trial['selected_indicators']}，"
            f"直方图衍生列数为 {trial['selected_histograms']}。至少一折须同时保留两类新增特征。",
        ]
    if boost:
        lines += [
            "",
            "## 提升树与 A2 误报上限",
            "",
            "B0 用训练折中位数填补，B1 将相同入选列的缺失交给树处理。"
            "主比较沿用固定成本网格。附加对照按本折 A2 的内层误报数限制候选，"
            "在满足预算的阈值中依次最小化漏报、误报和阈值。"
            "外层只验收，不调整模型或阈值。附加结果不参与主比较排名。",
            "",
            f"外层总误报不超过 {groups['A2']['fp']}，总漏报不超过 {groups['A2']['fn']} 时两项均达标。",
            "",
            "| 组别 | 阈值规则 | 误报 | 漏报 | 总分 | 两项达标 |",
            "|---|---|---:|---:|---:|---|",
        ]
        for arm in ("B0", "B1"):
            for rule, stats in (("原成本", groups[arm]), ("限误报", groups[arm]["limited"])):
                if not stats.get("feasible", True):
                    lines.append(f"| {arm} | {rule} | — | — | — | 无可行阈值 |")
                else:
                    mark = "是" if stats["within_limits"] else "否"
                    lines.append(
                        f"| {arm} | {rule} | {stats['fp']} | {stats['fn']} | {stats['cost']} | {mark} |"
                    )
        lines += [
            "",
            "| 组别 | 折 | 内层误报上限 | 内层误报 | 限误报阈值 | 外层误报 | 外层漏报 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ("B0", "B1"):
            limited = groups[arm]["limited"]
            if limited["feasible"]:
                for fold, item in enumerate(limited["folds"], 1):
                    lines.append(
                        f"| {arm} | {fold} | {item['fp_budget']} | {item['inner_fp']} | "
                        f"{item['threshold']:.7g} | {item['outer']['fp']} | {item['outer']['fn']} |"
                    )
    lines += [
        "",
        "## 主比较条件",
        "",
        f"候选须降低总成本、在至少 {summary['min_winning_folds']} 折改善、累计漏报不增加、"
        "配对区间上界低于零。特征组须保留新增特征，提升树还须满足 A2 的两项上限。"
        "合格候选依次按总成本、漏报数和组名升序排列。"
        "没有合格候选时保留 A0。",
        "",
        f"按类别重采样 {summary['bootstrap_samples']} 次，"
        f"给出 {summary['confidence']:.0%} 百分位区间，仅反映固定折外预测的抽样波动。",
        "",
        "| 组别 | 总分差 | 变化率 | FP 差 | FN 差 | 改善折数 | 配对区间 | 结论 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    labels = {
        "eligible": "符合主比较条件",
        "over_budget": "超过 A2 误报或漏报上限",
        "inconclusive": "证据不足",
        "manual_review": "漏报增加，人工决策",
        "no_improvement": "成本未降低",
        "no_added_features": "新增特征均被筛除",
        "incomplete_combination": "没有一折同时保留两类特征",
    }
    for name in variants[1:]:
        comparison = groups[name]["comparison"]
        pct = comparison["cost_delta_pct"]
        change = "无定义" if pct is None else f"{pct:+.2f}%"
        low, high = comparison["paired_cost_interval"]
        lines.append(
            f"| {name} | {comparison['cost_delta']:+d} | {change} | {comparison['fp_delta']:+d} | "
            f"{comparison['fn_delta']:+d} | {comparison['winning_folds']} | "
            f"[{low:.1f}, {high:.1f}] | {labels[comparison['status']]} |"
        )
    lines += [
        "",
        "![每折成本和错误分解](comparison.png)",
        "",
        "## 逐样本错误变化",
        "",
        "同一条样本由 A0 误判变为正确计作纠正，反向变化计作新增。两者相减可核对净变化。",
        "",
        "| 组别 | 纠正漏报 | 新增漏报 | 纠正误报 | 新增误报 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in variants[1:]:
        pair = groups[name]["comparison"]
        lines.append(
            f"| {name} | {pair['corrected_fn']} | {pair['introduced_fn']} | "
            f"{pair['corrected_fp']} | {pair['introduced_fp']} |"
        )
    lines += [
        "",
        "## 精确率与召回率",
        "",
        "各曲线使用一折外层留出样本，圆点标出内层已选阈值下的结果，无预测正例时不画点。"
        "图例为各折 AP，总表 AP 按合并后的折外概率计算。曲线只作诊断。",
        "",
        "![各折精确率与召回率](precision_recall.png)",
        "",
        "## 缺失程度与错误率",
        "",
        f"原始缺失率达到 {summary['high_missing_fraction']:.1%} 的样本划为高缺失组。"
        "分组只用于诊断。每折配对差与不再入选的基线特征见 [详细数据](summary.json)。",
        "",
        "漏报率的分母为实际正例，误报率的分母为实际负例。",
        "",
        "| 组别 | 缺失程度 | 样本数 | 正例 | 漏报 | 漏报率 | 负例 | 误报 | 误报率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in groups.items():
        for key, level in (("high_missing", "高"), ("low_missing", "低")):
            counts, rates = group[key], group[f"{key}_rates"]
            lines.append(
                f"| {name} | {level} | {counts['rows']} | {rates['positive']} | {counts['fn']} | "
                f"{_percent(rates['fn_rate'])} | {rates['negative']} | {counts['fp']} | "
                f"{_percent(rates['fp_rate'])} |"
            )
    _precision_recall_plot(directory, records, summary["outer_folds"], variants)
    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    positions = np.arange(1, summary["outer_folds"] + 1)
    width = 0.8 / len(variants)
    for index, name in enumerate(variants):
        offset = (index - (len(variants) - 1) / 2) * width
        left.bar(positions + offset, groups[name]["fold_costs"], width=width * 0.96, label=name)
    left.set(xlabel="Outer fold", ylabel="APS cost", title="Held-out cost by fold")
    left.set_xticks(positions)
    left.legend(loc="upper center", ncols=len(variants))
    left.margins(y=0.22)
    positive = [10 * groups[name]["fp"] for name in variants]
    right.bar(variants, positive, label="10 x FP")
    bars = right.bar(
        variants, [500 * groups[name]["fn"] for name in variants], bottom=positive, label="500 x FN"
    )
    right.bar_label(bars, labels=[str(groups[name]["cost"]) for name in variants], padding=3)
    right.margins(y=0.26)
    right.set(title="Total cost by error type", ylabel="APS cost")
    right.legend(loc="upper center", ncols=2)
    with atomic_output(directory / "comparison.png") as path:
        fig.savefig(path, dpi=150)
    with atomic_output(directory / "report.md") as path:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(summary, directory / "summary.json")
