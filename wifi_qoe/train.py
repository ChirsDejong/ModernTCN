"""Nested, by-site cross-validation and refit. Test recordings never tune a fold."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import samples
from .model import HERE, HORIZONS, TRIALS, classifier, columns, normalize
from .stream import FUSED, wall

EPOCHS = (3, 7, 14)
SEED = 20261216
OUT = HERE / "results"


def training_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fit(x, y, train_idx, predict_idx, config, names, epochs, device, save=None):
    torch.manual_seed(SEED)
    model = classifier(config, len(names)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.02)
    z = torch.as_tensor(x[:, -config["window"]:, :][:, :, [FUSED.index(k) for k in names]], device=device)
    yi = torch.as_tensor(y[train_idx], device=device)
    raw = z[train_idx, -1]
    mean, scale = raw.mean(0), raw.std(0).clamp_min(0.05)
    z = normalize(z, mean, scale, config).transpose(1, 2).contiguous()
    xt = z[train_idx]
    weight = ((yi == 0).sum(0) / (yi == 1).sum(0).clamp_min(1)).sqrt()
    result = {}
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for idx in torch.randperm(len(xt), device=device).split(256):
            opt.zero_grad(set_to_none=True)
            target = yi[idx]
            loss = F.binary_cross_entropy_with_logits(
                model(xt[idx]), target.clamp_min(0), pos_weight=weight, reduction="none")
            loss[target >= 0].mean().backward()
            opt.step()
        if epoch in epochs:
            model.eval()
            with torch.inference_mode():
                if len(predict_idx):
                    result[epoch] = torch.cat([model(v).sigmoid() for v in z[predict_idx].split(512)]).cpu().numpy()
                else:
                    result[epoch] = np.empty((0, len(HORIZONS)))
    if save:
        path, thresholds = save
        torch.save(dict(config=config, fields=names, horizons=HORIZONS, mean=mean.cpu(),
                        scale=scale.cpu(), state=model.cpu().state_dict(), thresholds=thresholds), path)
    return result


def metrics(y, pred):
    valid = y >= 0
    y, p = y[valid] == 1, pred[valid]
    tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2*tp / max(1, 2*tp + fp + fn),
                fpr=fp / max(1, int((~y).sum())))


def tune(trials, groups, y):
    """Per-horizon thresholds from predictions on inner validation groups only."""
    grid = np.arange(10, 101, 2) / 100
    scores = []
    for (i, epoch), validation in trials.items():
        f1 = []
        false_alarms = np.zeros((len(HORIZONS), len(grid)))
        negatives = np.zeros((len(HORIZONS), 1))
        for idx, prob in validation:
            assert len(np.unique(groups[idx])) == 1
            label = y[idx, :, None]
            pred = prob[:, :, None] >= grid
            false_alarms += (pred & (label == 0)).sum(0)
            negatives += (label == 0).sum(0)
            tp = (pred & (label == 1)).sum(0)
            denom = (pred & (label >= 0)).sum(0) + (label == 1).sum(0)
            f1.append(2 * tp / np.maximum(1, denom))
        mean = np.mean(f1, axis=0)
        fpr = false_alarms / np.maximum(1, negatives)
        mean[fpr > 0.10] = -1
        selected = mean.argmax(axis=1)
        thresholds = grid[selected]
        score = float(mean[0].max() * 0.75 + mean[1].max() * 0.25)
        scores.append(dict(trial=i, epoch=epoch, objective=score, thresholds=thresholds.tolist(),
                           validation_f1=mean.max(axis=1).tolist(),
                           validation_fpr=fpr[np.arange(len(HORIZONS)), selected].tolist()))
    return max(scores, key=lambda d: d["objective"]), scores


def experiment(data, mode, device, results=None):
    results = results or OUT
    sessions, groups, level, ts, x, y = data
    high = level == "high"
    sites = sorted(set(groups[high]))
    cache = {}
    choices = {}
    prob = np.zeros_like(y)
    pred = np.zeros_like(y, dtype=bool)
    for size in (len(sites)-2, len(sites)-1):
        for train in itertools.combinations(sites, size):
            train_idx = np.flatnonzero(high & np.isin(groups, train))
            val_idx = np.flatnonzero(high & ~np.isin(groups, train))
            for i, config in enumerate(TRIALS):
                res = fit(x, y, train_idx, val_idx, config, columns(config, mode), EPOCHS, device)
                for site in set(sites) - set(train):
                    mask = groups[val_idx] == site
                    for epoch, scores in res.items():
                        cache[train, site, i, epoch] = val_idx[mask], scores[mask]
            print(mode, "trained", train, flush=True)
    for test in sites + ["refit"]:
        train = tuple(s for s in sites if s != test)
        trials = {}
        for i, epoch in itertools.product(range(len(TRIALS)), EPOCHS):
            trials[i, epoch] = [cache[tuple(s for s in train if s != v), v, i, epoch] for v in train]
        chosen, history = tune(trials, groups, y)
        i, epoch, thresholds = chosen["trial"], chosen["epoch"], chosen["thresholds"]
        if test == "refit":
            idx = np.flatnonzero(~high)
            config = TRIALS[i]
            p = fit(x, y, np.flatnonzero(high), idx, config, columns(config, mode), [epoch],
                    device, (results / f"{mode}.pt", thresholds))[epoch]
        else:
            idx, p = cache[train, test, i, epoch]
        prob[idx] = p
        pred[idx] = p >= thresholds
        choices[test] = dict(train=train, chosen=chosen, search=history)
        if test != "refit":
            choices[test]["metrics"] = [metrics(y[idx, j], pred[idx, j]) for j in range(2)]
        print(mode, test, i, epoch, thresholds, choices[test].get("metrics", []), flush=True)
    choices["overall"] = [metrics(y[high, j], pred[high, j]) for j in range(2)]
    good = high & (y[:, 0] == 0)
    choices["early"] = metrics(y[good, 1], pred[good, 1])
    print("overall", mode, choices["overall"], "early", choices["early"], flush=True)
    (results / f"{mode}.json").write_text(json.dumps(dict(seed=SEED, configs=TRIALS, folds=choices),
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    with (results / f"{mode}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("session", "group", "level", "second", "target", "score", "bad",
                    "target_3s", "score_3s", "bad_3s", "k_station"))
        for s, g, l, t, yt, p, flag, row in zip(sessions, groups, level, ts, y, prob, pred, x):
            vals = [(int(a) if l == "high" and a >= 0 else "", round(float(b), 6), int(c))
                    for a, b, c in zip(yt, p, flag)]
            w.writerow((s, g, l, wall(t), *vals[0], *vals[1], int(row[-1, FUSED.index("k_station")])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--mode", choices=("hilog", "fused", "framework"))
    args = parser.parse_args()
    device = training_device()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    print("training on", device, torch.__version__, flush=True)
    OUT.mkdir(exist_ok=True)
    data = samples(args.root)
    for mode in ([args.mode] if args.mode else ["hilog", "fused", "framework"]):
        experiment(data, mode, device)
