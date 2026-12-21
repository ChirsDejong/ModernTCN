"""Score the separate December labels with frozen weights; audit events and baselines."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import cases, device_path, intervals, level_of, samples, targets
from .prepare import cache_name
from .predict import Predictor
from .stream import FUSED, seconds, wall
from .train import OUT, metrics


def event_rows(labels, sessions, ts, bad, kernel):
    for name, rows in labels.items():
        confidence = next(r["confidence"] for r in rows if r["confidence"] != "ignore")
        if confidence == "normal":
            continue
        merged = []
        for a, b in sorted(intervals(rows, confidence)):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(b, merged[-1][1])
            else:
                merged.append([a, b])
        for a, b in merged:
            valid = (sessions == name) & (ts + 1 > a) & (ts < b)
            alarms = ts[valid & bad]
            yield (name, confidence, wall(a), round(b - a, 3), int(valid.sum()),
                   int(kernel[valid].sum()), len(alarms), wall(alarms.min()) if len(alarms) else "",
                   int(bool(len(alarms)) and alarms.min() + 1 <= b))


def summarize(y, bad):
    good = y[:, 0] == 0
    return dict(now=metrics(y[:, 0], bad[:, 0]), future=metrics(y[:, 1], bad[:, 1]),
                persistence=metrics(y[:, 1], bad[:, 0]), early=metrics(y[good, 1], bad[good, 1]))


def with_disconnect(root, labels, sessions, ts, bad):
    """Compare the actual streaming decision (explicit WLAN down overrides the model)."""
    truth, decisions, overrides = [], [], 0
    for name, rows in labels.items():
        if level_of(rows) != "high":
            continue
        path = device_path(root, rows[0]["path"])
        mask = sessions == name
        preds = dict(zip(ts[mask], bad[mask]))
        with np.load(cache_name(path, root)) as cache:
            t, down = cache["t"], cache["down"]
        y = targets(t, rows)
        for key, lost, target in zip(t, down, y):
            if target >= 0 and (lost or key in preds):
                truth.append(target)
                decisions.append(lost or preds[key])
                overrides += int(lost)
    return dict(metrics(np.asarray(truth), np.asarray(decisions)), disconnected=overrides)


def evaluate(mode, holdout, root, results=None, cases_file="cases.csv", holdout_file="holdout.csv"):
    results = results or OUT
    with (results / f"{mode}.csv").open(encoding="utf-8") as f:
        cv = list(csv.DictReader(f))
    names, groups, _, ts, x, y = holdout
    predictor = Predictor(mode, results)
    p = np.array([predictor.score(v[-predictor.config["window"]:]) for v in x])
    bad = p >= predictor.thresholds
    result = {"dec_video": summarize(y, bad)}
    kernel = x[:, -1, FUSED.index("k_station")]
    result["dec_video"]["matched"] = int(kernel.sum())
    for name in np.unique(names):
        selection = names == name
        result[name] = summarize(y[selection], bad[selection])
    with (results / f"dec_{mode}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cv[0].keys())
        for s, g, t, yt, prob, flag, k in zip(names, groups, ts, y, p, bad, kernel):
            vals = [(int(a) if a >= 0 else "", round(float(b), 6), int(c))
                    for a, b, c in zip(yt, prob, flag)]
            writer.writerow((s, g, "holdout", wall(t), *vals[0], *vals[1], int(k)))

    labels = cases(cases_file)
    sn = np.array([r["session"] for r in cv])
    t = np.array([seconds(r["second"]) for r in cv])
    flags = np.array([[int(r["bad"]), int(r["bad_3s"])] for r in cv], dtype=bool)
    ks = np.array([int(r["k_station"]) for r in cv])
    high = np.array([r["level"] == "high" for r in cv])
    targets = np.array([[int(r["target"] or -1), int(r["target_3s"] or -1)] for r in cv])
    result["cv"] = summarize(targets[high], flags[high])
    result["cv"]["matched"] = int(ks[high].sum())
    game = sn == "shu_game"
    game_y = np.zeros(len(t), dtype=int)
    for a, b in intervals(labels.get("shu_game", []), "proxy"):
        game_y[(t + 1 > a) & (t < b)] = 1
    result["game_proxy"] = metrics(game_y[game], flags[game, 0])

    events = list(event_rows(labels, sn, t, flags[:, 0], ks))
    events += list(event_rows(cases(holdout_file), names, ts, bad[:, 0], kernel))
    with (results / f"events_{mode}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("session", "confidence", "start_second", "duration_s",
                         "scored_s", "k_matched_s", "bad_s", "first_bad_second", "by_event_end"))
        writer.writerows(events)
    result["cv"]["with_disconnect"] = with_disconnect(root, labels, sn, t, flags[:, 0])
    result["dec_video"]["with_disconnect"] = with_disconnect(
        root, cases(holdout_file), names, ts, bad[:, 0])
    for title, sessions in (("cv", set(sn[high])), ("dec_video", set(names))):
        subset = [r for r in events if r[0] in sessions]
        result[title]["events"] = dict(total=len(subset), covered=sum(r[4] > 0 for r in subset),
                                       hit=sum(r[6] > 0 for r in subset), by_end=sum(r[8] for r in subset))
    print(mode, result["cv"], result["dec_video"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    torch.set_num_threads(1)
    parser.add_argument("--results", type=Path, required=True, help="训练输出目录")
    args = parser.parse_args()
    root = args.root
    held = samples(root, "holdout.csv")
    report = {"hilog": evaluate("hilog", held, root, args.results)}
    (args.results / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
