"""Export trusted, local training checkpoints for the NumPy dashboard runtime."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from wifi_qoe.model import COMPACT, HORIZONS
from wifi_qoe.stream import seconds
from .trees import METHODS


def hist_gbdt(heads):
    roots, nodes, offset = [], [], 0
    for head in heads:
        roots.append([])
        for tree, in head._predictors:
            a = tree.nodes.copy()
            if a["is_categorical"].any():
                raise ValueError("仅支持数值树")
            roots[-1].append(offset)
            for key in ("left", "right"):
                a[key] = offset + np.where(a["is_leaf"], np.arange(len(a)), a[key])
            nodes.append(a)
            offset += len(a)
    n = np.concatenate(nodes)
    return dict(root=roots, bias=[h._baseline_prediction.item() for h in heads],
                feature=n["feature_idx"], border=n["num_threshold"], value=n["value"],
                left=n["left"], right=n["right"], depth=n["depth"].max())


def catboost(heads):
    roots, bias, trees, values = [], [], [], []
    with TemporaryDirectory() as work:
        path = Path(work) / "cat.json"
        for head in heads:
            head.save_model(str(path), format="json")
            model = json.loads(path.read_text(encoding="utf-8"))
            factor, (intercept,) = model["scale_and_bias"]
            bias.append(intercept)
            roots.append([])
            for tree in model["oblivious_trees"]:
                roots[-1].append(len(values))
                values.extend(factor * v for v in tree["leaf_values"])
                splits = tree["splits"] or []
                if any(s["split_type"] != "FloatFeature" for s in splits):
                    raise ValueError("仅支持数值树")
                trees.append(splits)
    depth = max(map(len, trees))
    features = np.zeros((len(trees), depth), dtype=np.int32)
    borders = np.full(features.shape, np.inf, dtype=np.float32)
    for i, splits in enumerate(trees):
        for j, s in enumerate(splits):
            features[i, j] = s["float_feature_index"]
            borders[i, j] = s["border"]
    shape = (*np.shape(roots), depth)
    return dict(root=roots, bias=bias, value=values, bit=1 << np.arange(depth),
                feature=features.reshape(shape), border=borders.reshape(shape))


def export(run, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    with (run / "windows.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    archive = dict(session=[r["session"] for r in rows],
                   time=[int(seconds(r["second"])) for r in rows], seed=seed)
    for method in METHODS:
        base = run / method / str(seed)
        c = joblib.load(base / "model.joblib")
        if c["method"] != method or c["seed"] != seed:
            raise ValueError(f"{method} 模型来源不一致")
        if tuple(c["fields"]) != COMPACT or tuple(c["horizons"]) != HORIZONS:
            raise ValueError("看板只接受原始 15 项输入及双输出权重")
        params = (hist_gbdt if method == "hist_gbdt" else catboost)(c["state"][1])
        params.update({k: c[k] for k in ("method", "fields", "horizons", "window", "seed", "thresholds")})
        np.savez_compressed(out / f"{method}.npz", **params, mean=c["mean"].numpy(), scale=c["scale"].numpy())
        archive[method] = np.load(base / "scores.npy")
        if archive[method].shape != (len(rows), 2):
            raise ValueError(f"{method} 窗口数不一致")
    np.savez_compressed(out / "tree_scores.npz", **archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.seed, args.out)
