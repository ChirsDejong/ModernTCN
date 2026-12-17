"""Pair documented playback intervals with observations without crossing device boundaries."""
import csv
from collections import defaultdict
from math import ceil, floor

import numpy as np

from . import log_paths
from .model import HERE, HORIZONS, TRIALS, window_rows
from .prepare import cache_name
from .stream import FUSED, seconds


def cases(filename="cases.csv"):
    sessions = defaultdict(list)
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sessions[row["session"]].append(row)
    return sessions


def device_path(root, pattern):
    matches = log_paths.matching_devices(log_paths.replay_root(root), pattern)
    if len(matches) != 1:
        raise ValueError(f"{pattern} 匹配到 {len(matches)} 个设备目录")
    return matches[0]


def intervals(rows, confidence):
    return [(seconds(r["start"]), seconds(r["end"])) for r in rows if r["confidence"] == confidence]


def level_of(rows):
    tag = next(r["confidence"] for r in rows if r["confidence"] != "ignore")
    return "high" if tag == "normal" else tag


def targets(t, rows):
    # Target t is the second [t,t+1); any overlap with a reported stall is positive.
    # An ignore interval never turns a stall into a negative example.
    r = rows[0]
    start, end = seconds(r["window_start"]), seconds(r["window_end"])
    y = np.full(len(t), -1, np.float32)
    y[(t >= floor(start)) & (t < end)] = 0
    for tag, value in (("ignore", -1), ("high", 1)):
        for a, b in intervals(rows, tag):
            y[(t + 1 > a) & (t < b) & (t >= floor(start)) & (t < end)] = value
    return y


def samples(root, filename="cases.csv", length=None):
    if log_paths.replay_root(root) == log_paths.DEMO:
        raise ValueError("演示切片仅供回放和标注。训练与评估请用 --root 指定原始日志目录。")
    data = []
    length = length or max(c["window"] for c in TRIALS)
    for name, rows in cases(filename).items():
        r = rows[0]
        path = device_path(root, r["path"])
        lo = floor(seconds(r["window_start"]))
        hi = ceil(seconds(r["window_end"]))
        with np.load(cache_name(path, root)) as cache:
            if tuple(cache["fields"]) != FUSED:
                raise ValueError("特征已变，需重新运行 wifi_qoe.prepare")
            t, x, down = cache["t"], cache["x"], cache["down"]
        source = ((s, v if np.isfinite(v[0]) else None, d) for s, v, d in zip(t, x, down))
        windows = {s: v for s, v, _ in window_rows(source, length) if lo <= s < hi and v is not None}
        ts = np.arange(lo, hi)
        labels = np.stack([targets(ts + h, rows) for h in HORIZONS], axis=1)
        level = level_of(rows)
        if level == "high" and not any(s in windows and y >= 0 for s, y in zip(ts, labels[:, 0])):
            raise ValueError(f"{name} 标注窗口无可用的模型输入，请检查主接口与时间戳")
        n = sum(1 for s in windows if windows[s][-1, FUSED.index("k_station")] == 1)
        print(f"{name:15} {level:6} valid={len(windows)}/{hi-lo} k={n} "
              f"event_sec={int((labels[:, 0] == 1).sum())}")
        for s, y in zip(ts, labels):
            if s in windows and (level != "high" or y[0] >= 0):
                data.append((name, r["group"], level, s, windows[s], y))
    return tuple(map(np.asarray, zip(*data)))
