"""Cross-device and advance-warning ablations. December labels never select a configuration."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import data, train
from .evaluate import event_rows
from .model import COMPACT, HERE
from .predict import Predictor
from .stream import FUSED, wall

OUT = HERE / "results"
# All trials change only the listed channel, learning target, or lookback.
VARIANTS = {
    "full15": ("full", False, 15),
    "no_app15": ("omit", False, 15),
    "full_early15": ("full", True, 15),
    "masked_early15": ("masked", True, 15),
    **{f"no_app_early{w}": ("omit", True, w) for w in (5, 15, 30, 60)},
}


def datasets(root, filename):
    # Use the same causal window generator, with extra history for longer candidates.
    rows = data.samples(root, filename, length=60)
    return tuple(a[rows[2] == "high"] for a in rows)


def only_before(y):
    out = y.copy()
    out[out[:, 0] != 0, 1] = -1
    return out


def hide_app_rtt(x):
    """Zero the observation but leave missing history padding untouched."""
    values = x.copy()
    channel = values[..., FUSED.index("app_rtt")]
    channel[np.isfinite(channel)] = 0
    return values


class NoAppRttPredictor(Predictor):
    """Diagnostic inference using the original hilog model with recalibrated cutoffs."""

    def __init__(self):
        super().__init__()
        report = json.loads((OUT / "robust.json").read_text(encoding="utf-8"))
        self.thresholds = np.array(report["mask_control"]["choice"]["thresholds"])

    def score(self, x):
        return super().score(hide_app_rtt(x))


def search(dev, tag, spec, device, folder):
    _, groups, _, _, x, y = dev
    policy, early, window = spec
    fields = tuple(k for k in COMPACT if not (k == "app_rtt" and policy == "omit"))
    config = dict(window=window, width=8, kernel=min(9, window), lr=0.001, inputs="compact")

    # Keep training augmentation separate from the inference-only control.
    def fit(tr, val, epochs, dest=None):
        values = x
        if policy == "masked":
            values = x.copy()
            mask = np.random.default_rng(train.SEED).choice(tr, size=len(tr)//2, replace=False)
            values[mask] = hide_app_rtt(values[mask])
        elif policy == "inference_mask" and dest is None:
            values = x.copy()
            values[val] = hide_app_rtt(values[val])
        return train.fit(values, only_before(y) if early else y, tr, val, config,
                         fields, epochs, device, dest)

    checkpoints = (14,) if policy == "inference_mask" else train.EPOCHS
    predictions = {e: [] for e in checkpoints}
    for group in np.unique(groups):
        val = np.flatnonzero(groups == group)
        for epoch, p in fit(np.flatnonzero(groups != group), val, checkpoints).items():
            predictions[epoch].append((val, p))
    # All advance scores have the same evaluation population, including the controls.
    choice, trials = train.tune({(0, e): v for e, v in predictions.items()}, groups, only_before(y))
    choice.pop("trial")
    path = folder / (tag + ".pt")
    epoch = choice["epoch"]
    fit(np.arange(len(x)), np.array([0]), [epoch], (path, choice["thresholds"]))
    print(tag, choice, flush=True)
    summary = dict(choice=choice, trials=trials, config=config, policy=policy, early=early)
    if tag in ("full15", "no_app_early5", "mask_control"):
        summary["by_site"] = {str(groups[idx[0]]): compare(y[idx], p, choice["thresholds"])
                              for idx, p in predictions[epoch]}
        if tag == "mask_control":
            summary["original_cutoffs"] = {str(groups[idx[0]]): compare(y[idx], p, [0.60, 0.52])
                                           for idx, p in predictions[epoch]}
    return summary


def compare(y, p, thresholds):
    result = {}
    for j, target in enumerate(("now", "before")):
        v = only_before(y)[:, j]
        valid = v >= 0
        prob, truth = p[valid, j], v[valid]
        m = train.metrics(truth, prob >= thresholds[j])
        # Average recall over the first 5% of the ROC, for equal-budget ranking only.
        negatives = np.sort(prob[truth == 0])
        positives = prob[truth == 1]
        # For every positive, what fraction of negatives outrank or tie it?
        ranks = 1 - np.searchsorted(negatives, positives, side="left") / len(negatives)
        m["mean_recall_fpr_0_05"] = float(np.maximum(0, 1 - ranks / 0.05).mean())
        result[target] = m
    # A deployed alarm can only gate on predictions, not on the unavailable current label.
    result["before_gate"] = train.metrics(only_before(y)[:, 1],
                                          (p[:, 0] < thresholds[0]) & (p[:, 1] >= thresholds[1]))
    return result


def score(model, held, labels, writer, tag):
    names, _, _, ts, x, y = held
    p = np.asarray([model.score(v[-model.config["window"]:]) for v in x])
    flags = p >= model.thresholds
    for n, t, v, a, b in zip(names, ts, y, p, flags):
        writer.writerow((tag, n, wall(t), int(v[0]), int(v[1]), *np.round(a, 6), *b.astype(int)))
    events = list(event_rows(labels, names, ts, flags[:, 0], x[:, -1, FUSED.index("k_station")]))
    result = {}
    for name in ["all", *np.unique(names)]:
        select = np.ones(len(names), bool) if name == "all" else names == name
        report = compare(y[select], p[select], model.thresholds)
        subset = [r for r in events if name == "all" or r[0] == name]
        report["events"] = dict(total=len(subset), hit=sum(r[6] > 0 for r in subset))
        result[name] = report
    print(tag, result["all"], flush=True)
    return result


def run(root):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    device = train.training_device()
    dev = datasets(root, "cases.csv")
    with TemporaryDirectory(dir=(HERE / "work").resolve()) as d:
        folder = Path(d)
        cv = {tag: search(dev, tag, spec, device, folder) for tag, spec in VARIANTS.items()}
        winner = max(cv, key=lambda tag: cv[tag]["choice"]["objective"])
        print("Chosen from November only", winner, flush=True)
        # Separate sensitivity check: hide application RTT only at inference.
        mask_test = search(dev, "mask_control", ("inference_mask", False, 15), device, folder)
        (OUT / "robust.pt").write_bytes((folder / f"{winner}.pt").read_bytes())
        torch.set_num_threads(1)
        held = datasets(root, "holdout.csv")
        labels = data.cases("holdout.csv")
        baseline = Predictor()
        actual = {}
        with (OUT / "robust_dec.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("trial", "session", "second", "target", "target_3s",
                             "score", "score_3s", "bad", "bad_3s"))
            actual["original"] = score(baseline, held, labels, writer, "original")
            for tag in cv:
                actual[tag] = score(Predictor(tag, folder), held, labels, writer, tag)
            masked = hide_app_rtt(held[4])
            actual["original_masked"] = score(baseline, (*held[:4], masked, held[5]),
                                               labels, writer, "original_masked")
            actual["recalibrated_mask"] = score(
                Predictor("mask_control", folder), (*held[:4], masked, held[5]),
                labels, writer, "recalibrated_mask")
    record = dict(seed=train.SEED, chosen=winner, november=cv, december=actual,
                  mask_control=mask_test)
    (OUT / "robust.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    run(parser.parse_args().root)
