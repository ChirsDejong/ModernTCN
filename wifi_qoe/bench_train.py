"""Time the production training loop in a fresh, isolated work directory."""

import argparse
import json
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from . import evaluate, prepare, train
from .data import cases, samples
from .model import HERE, TRIALS, columns


MODES = ("hilog", "fused", "framework")


def measure(fn, *args, device="cpu"):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    result = fn(*args)
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    stats = {"seconds": round(perf_counter() - start, 4)}
    if device == "cuda":
        stats.update(allocated_bytes=torch.cuda.max_memory_allocated(),
                     reserved_bytes=torch.cuda.max_memory_reserved())
    print(fn.__name__, stats, flush=True)
    return result, stats


def inventory(data, labels):
    names, groups, levels, _, _, y = data
    report = {}
    for level in np.unique(levels):
        selected = levels == level
        events = [r for rows in labels.values() for r in rows if r["confidence"] == level]
        report[str(level)] = dict(windows=int(selected.sum()), groups=len(set(groups[selected])),
                                  sessions=len(set(names[selected])), events=len(events))
        if level == "high":
            report[str(level)]["by_session"] = {
                name: int((names == name).sum()) for name in sorted(set(names[selected]))}
            for j, target in enumerate(("now", "future")):
                v = y[selected, j]
                report[str(level)][target] = dict(positive=int((v == 1).sum()),
                                                  negative=int((v == 0).sum()),
                                                  ignored=int((v < 0).sum()))
    return report


def input_sizes(root):
    devices = {p.parent.parent for p in root.rglob("hilog.*.txt") if p.parent.name == "hilog"}
    counts = {"devices": len(devices)}
    for directory, pattern in (("hilog", "hilog.*.txt"), ("kmsg", "hilog_kmsg.*")):
        files = [p for device in devices for p in (device / directory).glob(pattern)]
        counts[directory] = {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}
    counts.update(observed=0, valid=0)
    for path in prepare.WORK.glob("*.npz"):
        with np.load(path) as cache:
            counts["observed"] += len(cache["t"])
            counts["valid"] += int(np.isfinite(cache["x"][:, 0]).sum())
    return counts


def run(root):
    device = train.training_device()
    print("training on", device, torch.__version__, flush=True)
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    isolated = Path(mkdtemp(prefix="train_", dir=work))
    print("isolated run:", isolated, flush=True)
    prepare.WORK = isolated / "cache"
    output = isolated / "results"
    output.mkdir()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    gpu = torch.cuda.get_device_name() if device == "cuda" else None
    result = dict(started=datetime.now().astimezone().isoformat(timespec="seconds"),
                  torch=torch.__version__, device=device, cuda=torch.version.cuda,
                  gpu="Apple GPU" if device == "mps" else gpu, seed=train.SEED)
    _, result["extract"] = measure(prepare.extract, root)
    data, result["load_training"] = measure(samples, root)
    result["inputs"] = input_sizes(root)
    result["training"] = inventory(data, cases())
    result["search"] = {}
    for mode in MODES:
        _, result["search"][mode] = measure(train.experiment, data, mode, device, output, device=device)
    torch.set_num_threads(1)
    held, result["load_holdout"] = measure(samples, root, "holdout.csv")
    result["holdout"] = inventory(held, cases("holdout.csv"))
    result["evaluation"] = {}
    report = {}
    for mode in MODES:
        report[mode], result["evaluation"][mode] = measure(evaluate.evaluate, mode, held, root, output)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fixed = result["fixed"] = {}
    _, _, levels, _, x, y = data
    tr, pred = np.flatnonzero(levels == "high"), np.flatnonzero(levels != "high")
    torch.set_num_threads(2)
    for mode in MODES:
        saved = json.loads((output / f"{mode}.json").read_text(encoding="utf-8"))
        chosen = saved["folds"]["refit"]["chosen"]
        cfg = TRIALS[chosen["trial"]]
        path = isolated / f"fixed_{mode}.pt"
        timings = []
        for _ in range(3):
            _, timing = measure(train.fit, x, y, tr, pred, cfg, columns(cfg, mode),
                                [chosen["epoch"]], device, (path, chosen["thresholds"]), device=device)
            timings.append(timing)
        repeat = torch.load(path, weights_only=True, map_location="cpu")
        original = torch.load(HERE / "results" / f"{mode}.pt", weights_only=True, map_location="cpu")
        identical = repeat["state"].keys() == original["state"].keys() and all(
            torch.equal(v, original["state"][k]) for k, v in repeat["state"].items())
        fixed[mode] = dict(config=cfg, epochs=chosen["epoch"], thresholds=chosen["thresholds"],
                           updates=ceil(len(tr) / 256) * chosen["epoch"], times=timings,
                           median_s=median(t["seconds"] for t in timings),
                           matches_original_weights=identical)
    common = result["load_training"]["seconds"] + result["load_holdout"]["seconds"]
    result["stage_totals_s"] = {
        "cached_fixed_hilog": round(common + fixed["hilog"]["median_s"]
                                    + result["evaluation"]["hilog"]["seconds"], 4),
        "cached_search_hilog": round(common + result["search"]["hilog"]["seconds"]
                                     + result["evaluation"]["hilog"]["seconds"], 4),
        "full_search_all": round(result["extract"]["seconds"] + common
                                 + sum(s["seconds"] for s in result["search"].values())
                                 + sum(s["seconds"] for s in result["evaluation"].values()), 4)}
    dest = isolated / "train_benchmark.json"
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("timing report", dest, result["stage_totals_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    run(parser.parse_args().root)
