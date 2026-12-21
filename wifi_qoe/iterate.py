"""Build an isolated candidate from reviewed labels, leaving the reference run intact."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch

from . import prepare
from .data import samples
from .evaluate import evaluate
from .labels import FIELDS, validate
from .panel import HERE, MODES, build
from .train import experiment, training_device


def run(root, out, cases, holdout, add=None):
    started = perf_counter()
    development, held = validate(root, cases, holdout, add)
    if len({r["group"] for r in development if r["confidence"] == "high"}) < 3:
        raise ValueError("分组调参、训练和回测至少需要三组含卡顿的开发样本")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cases, holdout = out / "cases.csv", out / "holdout.csv"
    for path, rows in ((cases, development), (holdout, held)):
        with path.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    results = out / "results"
    results.mkdir()
    old_work = prepare.WORK
    try:
        prepare.WORK = out / "cache"
        prepare.extract(root)
        data, test = samples(root, cases), samples(root, holdout)
        torch.set_num_threads(2)
        torch.backends.cudnn.deterministic = True
        device = training_device()
        print("training on", device, torch.__version__, flush=True)
        for mode in MODES:
            experiment(data, mode, device, results)
        torch.set_num_threads(1)
        report = {m: evaluate(m, test, root, results, cases, holdout) for m in MODES}
        (results / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        build(root, results, cases, holdout)
    finally:
        prepare.WORK = old_work
    print(f"候选完成，用时 {perf_counter()-started:.2f} 秒。原始模型未替换。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--cases", type=Path, default=HERE / "cases.csv")
    parser.add_argument("--holdout", type=Path, default=HERE / "holdout.csv")
    parser.add_argument("--add", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
