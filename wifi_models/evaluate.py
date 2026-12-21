"""Compare trained models at thresholds fixed exclusively on development folds."""
import csv
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from wifi_qoe.evaluate import event_rows
from wifi_qoe.model import COMPACT, HORIZONS
from wifi_qoe.stream import wall
from wifi_qoe.train import metrics
from .dataset import WINDOW
from .modern_tcn import frozen_scores
from .train import false_alarm_cut, thresholds


def classification(y, p, cut):
    keep = y >= 0
    a, s = y[keep], p[keep]
    result = metrics(a, s >= cut)
    # Pure-normal captures are useful for false alarm measurement, not ranking.
    if len(np.unique(a)) == 2:
        result.update(auc=roc_auc_score(a, s), ap=average_precision_score(a, s))
    else:
        result.update(auc=None, ap=None)
    return result


def event_counts(data, mask, bad, name=None):
    labels = data.events if name is None else {name: data.events[name]}
    events = list(event_rows(labels, data.session[mask], data.time[mask], bad, np.zeros(mask.sum())))
    return dict(events=len(events), hit=sum(e[6] > 0 for e in events), by_end=sum(e[8] for e in events))


def retrospective(data, scores):
    """Ranking diagnostic on the holdout. Never return or persist fitted cutoffs."""
    result = {}
    for j, prefix in enumerate(("now", "early")[:scores.shape[1]]):
        m = data.held & (data.y[:, j] >= 0)
        if j:
            m &= data.y[:, 0] == 0
        y, p = data.y[m, j], scores[m, j]
        if not (y == 0).any():
            continue
        bad = p >= false_alarm_cut(p[y == 0])
        result[prefix + "_tp"] = int(bad[y == 1].sum())
        result[prefix + "_fp"] = int(bad[y == 0].sum())
        if j == 0:
            result.update(event_counts(data, m, bad))
    return result


def trial(data, scores, method, seed):
    cuts = thresholds(data, scores)
    rows = []
    for split, values, mask in (("dev", data.group, ~data.held), ("holdout", data.session, data.held)):
        for name in [*np.unique(values[mask]), None]:
            m = mask if name is None else mask & (values == name)
            row = dict(method=method, seed=seed, split=split, scope="total" if name is None else "group",
                       name=name, threshold=cuts[0])
            targets = [("now", 0, m)]
            if len(cuts) == 2:
                row["threshold_3s"] = cuts[1]
                targets.extend([("future", 1, m), ("early", 1, m & (data.y[:, 0] == 0))])
            for prefix, j, subset in targets:
                result = classification(data.y[subset, j], scores[subset, j], cuts[j])
                row.update({f"{prefix}_{k}": v for k, v in result.items()})
            if split == "holdout":
                row.update(event_counts(data, m, scores[m, 0] >= cuts[0], name))
            rows.append(row)
    return rows


def aggregate(df):
    groups = df[(df.split == "dev") & (df.scope == "group")].groupby(["method", "seed"])
    cv = groups.agg(cv_auc=("now_auc", "mean"), worst_auc=("now_auc", "min"))
    if "early_auc" in df:
        cv["cv_early_auc"] = groups["early_auc"].mean()
    test = df[(df.split == "holdout") & (df.scope == "total")].set_index(["method", "seed"])
    trials = cv.join(test)
    cols = ["cv_auc", "worst_auc", "now_auc", "now_ap", "now_f1", "now_recall", "now_fpr",
            "events", "hit", "by_end", "future_auc", "cv_early_auc", "early_auc", "early_ap",
            "early_precision", "early_recall", "early_fpr"]
    grouped = trials.groupby(level="method")
    result = grouped[[k for k in cols if k in trials]].median()
    for key in ("now_auc", "now_fpr", "hit", "early_auc"):
        if key not in trials:
            continue
        result[key + "_min"] = grouped[key].min()
        result[key + "_max"] = grouped[key].max()
    return result.sort_values("cv_auc", ascending=False)


def write_report(data, output, methods, seeds, epochs, devices, bundled):
    horizons = HORIZONS[:data.y.shape[1]]
    meta = dict(source="bundled" if bundled else "raw", window=WINDOW, fields=data.fields, horizons=horizons,
                methods=methods, seeds=seeds, epochs=epochs, devices=devices,
                development=int((~data.held).sum()), holdout=int(data.held.sum()))
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # The i-th row after the header identifies scores.npy[i] for every method and seed.
    with (output / "windows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("session", "group", "held", "second", *("target", "target_3s")[:len(horizons)]))
        for n, group, held, t, y in zip(data.session, data.group, data.held, data.time, data.y):
            writer.writerow((n, group, int(held), wall(t), *map(int, y)))
    rows, diagnostics = [], []
    for method in methods:
        for seed in seeds:
            scores = np.load(output / method / str(seed) / "scores.npy")
            rows.extend(trial(data, scores, method, seed))
            diagnostics.append(dict(method=method, seed=seed, **retrospective(data, scores)))
    diagnostic = pd.DataFrame(diagnostics)
    diagnostic.to_csv(output / "retrospective.csv", index=False)
    results = pd.DataFrame(rows)
    summary = aggregate(results)
    results.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv")
    title = "随仓脱敏切片探索性对照" if bundled else "原始 hilog 对照"
    now = data.y[data.held, 0]
    report = [
        f"# Wi-Fi 卡顿预测 · {title}", "",
        f"开发集 {meta['development']:,} 秒，留出集 {meta['holdout']:,} 秒。"
        f"每种方法跑 {len(seeds)} 个种子，神经网络训练 {epochs} 轮。各列分别取中位数，区间为最小值至最大值。",
        "", "## 当前秒识别", "",
        "按开发集留组 AUC 的场景平均值排序。AUC 衡量把卡顿排在正常之前的能力，0.5 接近随机。"
        "最差列取每轮最低场景 AUC。只含单类的场景不计 AUC。后五列均为留出集。",
        "", f"留出集当前卡顿 {(now == 1).sum():,} 秒，正常 {(now == 0).sum():,} 秒。"
        "报警秒与卡顿段有交集即算命中，结束前命中还要求该秒结束时卡顿尚未结束或刚好结束。",
        "", "| 方法 | 留组平均 | 最差 | 留出 AUC | 召回率 | 正常秒误报率（范围） | 命中段 / 总段 | 结束前命中 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, r in summary.iterrows():
        report.append(f"| {method} | {r.cv_auc:.3f} | {r.worst_auc:.3f} | {r.now_auc:.3f} | "
                      f"{r.now_recall:.1%} | {r.now_fpr:.1%}（{r.now_fpr_min:.1%}–{r.now_fpr_max:.1%}）"
                      f" | {r.hit:g}/{r.events:g} | {r.by_end:g} |")
    if horizons == (0,):
        report += ["", "仅训练当前秒。阈值按开发集留组正常秒的 5% 误报上限标定，留出集不重新调参。",
                   "", "[各方法汇总](summary.csv) · [每轮和每场明细](metrics.csv) · [实验配置](run.json)"]
        (output / "REPORT.md").write_text("\n".join(report).replace("nan", "—") + "\n", encoding="utf-8")
        return summary
    early = data.y[data.held & (data.y[:, 0] == 0), 1]
    if bundled and data.fields == COMPACT and (reference := frozen_scores(data.x[data.held])) is not None:
        p, cuts = reference
        current = classification(now, p[:, 0], cuts[0])
        warning = classification(early, p[now == 0, 1], cuts[1])
        counts = event_counts(data, data.held, p[:, 0] >= cuts[0])
        report += ["", "### 仓库原有 ModernTCN 权重", "",
                   f"单独加载 `wifi_qoe/results/hilog.pt`，保留原阈值 {cuts[0]:g} 和 {cuts[1]:g}。"
                   f"当前秒 AUC {current['auc']:.3f}，误报率 {current['fpr']:.1%}，"
                   f"命中 {counts['hit']}/{counts['events']} 段，其中 {counts['by_end']} 段结束前命中。"
                   f"当前正常时第 3 秒预警 AUC {warning['auc']:.3f}，误报率 {warning['fpr']:.1%}。"
                   "此处为单份权重的复测，上表 modern_tcn 按本次统一流程重新训练和标定。"]
    report += ["", "## 第 3 秒预警", "",
               "全部有效目标包含卡顿延续。留组平均和右侧四列只评估当前真实正常且第 3 秒有标签的时刻。"
               f"其中第 3 秒卡顿 {(early == 1).sum():,} 次，正常 {(early == 0).sum():,} 次。"
               "观测秒结束到目标秒开始约 2 秒，未扣采集延迟。", "",
               "| 方法 | 留组平均 AUC | 留出全部目标 AUC | 留出当前正常时 AUC（范围） | 精确率 | 召回率 | 误报率 |",
               "|---|---:|---:|---:|---:|---:|"]
    for method, r in summary.iterrows():
        report.append(f"| {method} | {r.cv_early_auc:.3f} | {r.future_auc:.3f} | {r.early_auc:.3f}（{r.early_auc_min:.3f}–"
                      f"{r.early_auc_max:.3f}） | {r.early_precision:.1%} | {r.early_recall:.1%} | "
                      f"{r.early_fpr:.1%} |")
    report += ["", "两个阈值各自在开发集留组分数上限制合计误报率不超过 5%，预警阈值只用当前正常子集。"
               "留出集直接使用锁定阈值，可能超限。指标只反映模型分数，未叠加动态阈值、延续或断网规则。",
               "", "## 同误报预算下的事后诊断", "",
               "下表用留出标签事后对齐两项任务各自的误报预算，均不超过正常秒的 5%。"
               "每种方法在所有留出设备之间共用同一分界点，同分不拆分。这些分界点不写入权重，不能用于上线。",
               "", "| 方法 | 当前命中秒 | 当前误报秒 | 命中段 | 结束前命中 | 预警命中秒 | 预警误报秒 |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    counts = diagnostic.groupby("method").median().reindex(summary.index)
    for method, row in counts.iterrows():
        values = [row.get(k, np.nan) for k in ("now_tp", "now_fp", "hit", "by_end", "early_tp", "early_fp")]
        report.append(f"| {method} | " + " | ".join(f"{v:g}" for v in values) + " |")
    report += ["", "[各方法汇总](summary.csv) · [每轮和每场明细](metrics.csv) · "
               "[事后诊断](retrospective.csv) · [实验配置](run.json)"]
    (output / "REPORT.md").write_text("\n".join(report).replace("nan", "—") + "\n", encoding="utf-8")
    return summary
