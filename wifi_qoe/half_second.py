"""Interleave two one-second models at 500 ms offsets. Reuse weights, not input rows."""
import argparse
import csv
import json
from itertools import tee
from math import floor
from pathlib import Path

import numpy as np
import torch

from .data import cases, device_path, intervals
from .model import HERE
from .predict import Predictor
from .stream import buckets, file_streams, seconds, wall
from .train import metrics


def overlap(halves):
    """Emit a trailing 1 s bucket as soon as its second half closes."""
    last = prev = None
    for t, b in halves:
        if last is not None and last + 0.5 == t:
            merged = {**prev, **b, "ai": {**prev["ai"], **b["ai"]},
                      "polls": prev["polls"] + b["polls"], "rtts": prev["rtts"] + b["rtts"]}
            if "lag" in prev and "lag" in b:
                merged["lag"] = min(prev["lag"], b["lag"])
            yield last, merged
        else:
            if last is not None:
                yield last, prev.copy()
            if t % 1:
                yield t - 0.5, b.copy()
        last, prev = t, b
    if last is not None and last % 1 == 0:
        yield last, prev.copy()


def interleaved(streams, model, start=None, end=None, *, on_second=None):
    # The clock drives the matching iterator, avoiding a look-ahead into the next half.
    clock, even, odd = tee(overlap(buckets(streams, "hilog", half=True)), 3)
    aligned = model.output((t, b) for t, b in even if t % 1 == 0)
    shifted = model.output((t, b) for t, b in odd if t % 1 != 0)
    for t, bucket in clock:
        if end is not None and t >= end:
            break
        if on_second and t % 1 == 0:
            on_second(t, bucket)  # Shifted predictions reuse the last complete natural second.
        key, decision = next(shifted if t % 1 else aligned)
        assert key == t
        if start is None or t >= start:
            yield key, decision


def stamp(t):
    return wall(t) + (".500" if t % 1 else ".000")


def compare(root):
    """Use the same millisecond event boundaries for both playback schedules."""
    torch.set_num_threads(1)
    model = Predictor()
    report = {}
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    with (work / "half_second.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("session", "decision_time", "score", "bad", "status", "score_3s", "bad_3s"))
        for name, rows in cases("holdout.csv").items():
            label = rows[0]
            lo, hi = seconds(label["window_start"]), seconds(label["window_end"])
            path = device_path(root, label["path"]) / "hilog"
            stream = file_streams(path, "hilog.*.txt")
            times, flags = [], []
            for t, row in interleaved(stream, model, floor(lo), hi):
                if t + 1 > hi or row[0] == "未知":
                    continue
                writer.writerow((name, stamp(t+1), row[1], int(row[0] == "差"), row[4], row[3],
                                 int(row[2] == "差") if row[3] else ""))
                times.append(t+1)
                flags.append(row[0] == "差")
            ts = np.asarray(times)
            bad = np.asarray(flags)
            events = intervals(rows, "high")
            result = {}
            paired = []
            for key, period in (("one", 1), ("half", 0.5)):
                slots = ts % period == 0
                y = np.zeros(len(times), dtype=int)
                for a, b in intervals(rows, "ignore"):
                    y[(ts > a) & (ts <= b)] = -1
                latency = []
                for a, b in events:
                    within = (ts > a) & (ts <= b)
                    y[within] = 1
                    hit = ts[within & slots & bad]
                    latency.append(float(hit.min()-a) if hit.size else None)
                seen = [v for v in latency if v is not None]
                result[key] = dict(decisions=metrics(y[slots], bad[slots]), hits=len(seen),
                                   events=len(events), median_s=float(np.median(seen)) if seen else None)
                paired.append(latency)
            gain = [a-b for a, b in zip(*paired) if a is not None and b is not None]
            result["earlier"] = sum(g > 0 for g in gain)
            result["total_gain_s"] = sum(gain)
            report[name] = result
    (work / "half_second.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    compare(parser.parse_args().root)
