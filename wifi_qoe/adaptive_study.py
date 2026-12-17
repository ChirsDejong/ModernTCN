"""Calibrate only the decision layer using archived, out-of-group hilog predictions."""
import csv
import itertools
import json

import numpy as np

from .adaptive import History, WEIGHTS, thresholds
from .data import cases
from .evaluate import event_rows, summarize
from .model import HERE
from .stream import seconds, wall


def replay(panels, split):
    # The replay archive contains uninterrupted observations, even in ignored intervals.
    rows = []
    for panel in panels:
        if panel["split"] != split:
            continue
        history = History()
        start = int(seconds(panel["start"]))
        truth = panel["truth"] + [-1] * 3
        for i, (info, state) in enumerate(zip(panel["info"], panel["states"])):
            context = history.update(start + i, info, state == 2)
            score = panel["cv"][0][i]
            if score is None:
                continue
            rows.append((panel["name"], start + i, [truth[i], truth[i+3]], score[::2],
                         panel["config"][0][:2], context, score[1::2]))
    name, t, y, p, base, context, flags = map(np.asarray, zip(*rows))
    if not np.array_equal(p >= base, flags):
        raise ValueError("归档分数与基线判决不匹配，请核对模型和舍入")
    return name, t, y, p, base, context


def select(groups, y, p, base, context):
    """Choose each head separately by equal-site F1 at pooled FPR <= 10%."""
    grid = np.array(list(itertools.product(np.arange(0, 31, 5) / 100, repeat=3)))
    selected = []
    for j in range(2):
        valid = y[:, j] >= 0
        bad = p[:, j, None] >= thresholds(base[:, j, None], context, grid)
        fpr = bad[y[:, j] == 0].mean(0)
        f1 = []
        for group in np.unique(groups):
            mask = valid & (groups == group)
            pos = mask & (y[:, j] == 1)
            f1.append(2 * bad[pos].sum(0) / np.maximum(1, pos.sum() + bad[mask].sum(0)))
        allowed = fpr <= 0.10
        if not allowed.any():
            allowed = fpr == fpr.min()
        selected.append(grid[np.where(allowed, np.mean(f1, axis=0), -1).argmax()])
    return np.array(selected)


def report(labels, name, t, y, flags):
    events = list(event_rows({n: labels[n] for n in np.unique(name)}, name, t,
                             flags[:, 0], np.zeros(len(name))))
    return dict(**summarize(y, flags), events=len(events), hit=sum(r[6] > 0 for r in events),
                by_end=sum(r[8] for r in events))


def matched_false_alarms(y, margin, budget):
    """Retrospective comparison only. Never use this offset for streaming."""
    negatives = np.sort(margin[y == 0])
    return margin > negatives[-budget - 1]


def run():
    archive = (HERE / "results/replay.html").read_text(encoding="utf-8")
    panels, _ = json.JSONDecoder().raw_decode(archive.split("const data=", 1)[1])
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    summary = {}
    with (work / "adaptive.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("session", "group", "second", "target", "score", "base", "threshold",
                      "target_3s", "score_3s", "base_3s", "threshold_3s"))
        for split, filename in (("cv", "cases.csv"), ("holdout", "holdout.csv")):
            name, t, y, p, base, context = replay(panels, split)
            labels = cases(filename)
            groups = np.array([labels[n][0]["group"] for n in name])
            methods = {"fixed": p >= base}
            if split == "cv":
                weights = select(groups, y, p, base, context)
                summary["weights"] = weights.tolist()
                print("November weights", weights.tolist())
                if not np.array_equal(weights, WEIGHTS):
                    raise ValueError("选择结果与命令行参数不同，请核对归档版本")
                # Stress test for the calibration layer only. Base folds are already frozen.
                refit = np.zeros_like(p, dtype=bool)
                for group in np.unique(groups):
                    m = groups == group
                    w = select(groups[~m], y[~m], p[~m], base[~m], context[~m])
                    refit[m] = p[m] >= thresholds(base[m], context[m], w)
                methods["leave_group_out"] = refit
            cuts = thresholds(base, context, weights)
            methods["adaptive"] = p >= cuts
            if split == "holdout":
                budget = int(methods["fixed"][y[:, 0] == 0, 0].sum())
                matched = methods["adaptive"].copy()
                matched[:, 0] = matched_false_alarms(y[:, 0], p[:, 0] - cuts[:, 0], budget)
                methods["matched_now_diagnostic"] = matched
            section = summary[split] = {}
            keys = groups if split == "cv" else name
            for key in ["all", *np.unique(keys)]:
                m = np.ones(len(keys), bool) if key == "all" else keys == key
                section[key] = {}
                for mode, flags in methods.items():
                    result = report(labels, name[m], t[m], y[m], flags[m])
                    section[key][mode] = result
                    print(key, mode, f"{result['hit']}/{result['events']}", "by_end", result["by_end"],
                          *(tuple(round(result[k][metric], 4) for metric in ("recall", "fpr", "f1"))
                            for k in ("now", "future", "early")))
            for n, g, ts, truth, score, original, cut in zip(name, groups, t, y, p, base, cuts):
                out.writerow((n, g, wall(ts), *itertools.chain.from_iterable(zip(truth, score, original, cut))))
    (work / "adaptive.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
