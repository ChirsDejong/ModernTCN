"""Explore causal risk percentiles with the original hilog architecture and weights."""
import argparse
import csv
import json
from collections import deque
from math import floor, ceil
from pathlib import Path

import numpy as np
import torch

from .data import cases, device_path, level_of, samples, targets
from .evaluate import event_rows
from .model import HERE, window_rows
from .predict import Predictor
from .prepare import cache_name
from .stream import FUSED, seconds, wall
from .train import fit, metrics, training_device


class RelativeRisk:
    """Compare a score to preceding observations only, with a raw-score cold start."""

    def __init__(self):
        self.history = deque(maxlen=60)
        self.last = None

    def update(self, t, score):
        if self.last is None or t != self.last + 1 or score is None:
            self.history.clear()
        self.last = t
        if score is None:
            return None
        n = len(self.history)
        if n:
            prev = np.asarray(self.history)
            rank = ((prev < score).sum(0) + 0.5 * (prev == score).sum(0)) / n
        else:
            rank = score
        self.history.append(score)
        return score + min(1, n / 60) * (rank - score)


class RelativePredictor(Predictor):
    """Optional recalibration of the baseline with up to sixty earlier predictions."""

    def __init__(self, profile):
        super().__init__()
        params = json.loads((HERE / "results/relative.json").read_text(encoding="utf-8"))
        choices = params[profile]["november"]
        self.weights = np.array([c["weight"] for c in choices])
        self.thresholds = np.array([c["threshold"] for c in choices])

    def run(self, observations, start=None, end=None):
        history = RelativeRisk()
        for t, x, down in window_rows(observations, self.config["window"]):
            if end is not None and t >= end:
                break
            if start is not None and t < start - 60:
                continue
            raw = None if x is None else self.score(x)
            rank = history.update(t, raw)
            if start is not None and t < start:
                continue
            if down or x is None:
                yield t, None, "已断开" if down else "数据不足", 0
            else:
                yield t, raw*(1-self.weights) + rank*self.weights, "相对风险实验", 0


def full_windows(root, labels):
    for name, rows in labels.items():
        if level_of(rows) != "high":
            continue
        r = rows[0]
        lo = floor(seconds(r["window_start"]))
        hi = ceil(seconds(r["window_end"]))
        with np.load(cache_name(device_path(root, r["path"]), root)) as f:
            t, x = f["t"], f["x"]
        source = ((s, v if np.isfinite(v[0]) else None, False) for s, v in zip(t, x))
        keep = [(s, v) for s, v, _ in window_rows(source, 15) if lo-60 <= s < hi and v is not None]
        ts, values = map(np.array, zip(*keep))
        y = np.stack([targets(ts+h, rows) for h in (0, 3)], axis=1)
        yield name, r["group"], ts, values, y


def gather(root, labels, model, development=None):
    rows = []
    for name, group, ts, x, y in full_windows(root, labels):
        if development is None:
            p = np.array([model.score(v) for v in x])
        else:
            groups, train_x, train_y = development
            all_x = np.concatenate([train_x, x])
            pred = np.arange(len(train_x), len(all_x))
            # No test windows contribute to gradients, class weights or batch statistics.
            p = fit(all_x, train_y, np.flatnonzero(groups != group), pred, model.config,
                    tuple(FUSED[k] for k in model.indices), (14,), training_device())[14]
        relative = RelativeRisk()
        rank = np.asarray([relative.update(t, v) for t, v in zip(ts, p)])
        mask = y[:, 0] >= 0
        rows.append((np.repeat(name, mask.sum()), np.repeat(group, mask.sum()), ts[mask],
                     y[mask], p[mask], rank[mask]))
    return tuple(np.concatenate(v) for v in zip(*rows))


def select(dev, head, budget, site_cap):
    _, g, _, y, raw, rank = dev
    valid = (y[:, head] >= 0) & ((head == 0) | (y[:, 0] == 0))
    options = []
    for weight in (0, 0.5, 0.8, 1):
        p = raw[:, head]*(1-weight) + rank[:, head]*weight
        for threshold in np.arange(10, 101) / 100:
            flags = p >= threshold
            pooled = metrics(y[valid, head], flags[valid])
            if pooled["fpr"] > budget:
                continue
            site = {}
            for group in np.unique(g):
                idx = valid & (g == group)
                site[str(group)] = metrics(y[idx, head], flags[idx])
            if max(d["fpr"] for d in site.values()) > site_cap:
                continue
            f1 = [d["f1"] for d in site.values()]
            # Give the weakest site as much weight as the mean to discourage one-site wins.
            options.append(dict(weight=weight, threshold=float(threshold), pooled=pooled,
                                site=site, objective=float((np.mean(f1) + min(f1))/2)))
    return max(options, key=lambda item: item["objective"])


def run(root):
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    names, groups, levels, ts, x, y = samples(root)
    idx = levels == "high"
    model = Predictor()
    assert model.config["window"] == 15
    dev = gather(root, cases(), model, (groups[idx], x[idx], y[idx]))
    profiles = {name: [select(dev, h, 0.10, limit) for h in (0, 1)]
                for name, limit in (("pooled", 1.0), ("site_limit", 0.15))}
    labels = cases("holdout.csv")
    names, _, ts, y, raw, rank = gather(root, labels, model)
    results = {}
    with (HERE / "results/relative_dec.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("profile", "session", "second", "score", "bad", "score_3s", "bad_3s"))
        for profile, choices in profiles.items():
            weight = np.array([c["weight"] for c in choices])
            thresholds = np.array([c["threshold"] for c in choices])
            p = raw * (1-weight) + rank * weight
            flags = p >= thresholds
            events = list(event_rows(labels, names, ts, flags[:, 0], np.zeros(len(names))))
            result = {"november": choices, "december": {}}
            for name in ["all", *np.unique(names)]:
                mask = names == name if name != "all" else np.ones(len(names), bool)
                early = mask & (y[:, 0] == 0)
                subset = [r for r in events if name == "all" or r[0] == name]
                result["december"][name] = dict(now=metrics(y[mask, 0], flags[mask, 0]),
                                                early=metrics(y[early, 1], flags[early, 1]),
                                                hit=sum(r[6] > 0 for r in subset), total=len(subset))
            print(profile, weight, thresholds, result["december"])
            results[profile] = result
            for s, t, v, b in zip(names, ts, p, flags):
                writer.writerow((profile, s, wall(t), round(v[0], 6), int(b[0]), round(v[1], 6), int(b[1])))
    (HERE / "results/relative.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    run(parser.parse_args().root)
