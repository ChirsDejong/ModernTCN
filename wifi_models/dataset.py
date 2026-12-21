"""Materialize the same causal hilog windows once for the whole comparison."""
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import numpy as np

from wifi_qoe import labels, log_paths
from wifi_qoe.data import targets
from wifi_qoe.model import COMPACT, HERE, HORIZONS, window_rows
from wifi_qoe.stream import HILOG, features, recordings, seconds
from .context import FIELDS, context_rows

WINDOW = 15
COLUMNS = [HILOG.index(k) for k in COMPACT]


@dataclass
class Dataset:
    session: np.ndarray
    group: np.ndarray
    held: np.ndarray
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    events: dict
    fields: tuple = COMPACT


def load(root=None, cases=HERE / "cases.csv", holdout=HERE / "holdout.csv", *, bundled=False,
         feature_set="compact"):
    fields = FIELDS[feature_set]
    if bundled:
        if root is not None or cases != HERE / "cases.csv" or holdout != HERE / "holdout.csv":
            raise ValueError("随仓切片仅供探索性比较，请使用随仓两份标注表")
        root = log_paths.DEMO
    else:
        if root is None or Path(root).resolve() == log_paths.DEMO:
            raise ValueError("请指定原始采集根目录，或明确指定 --bundled 做切片实验")
        root = Path(root).resolve()
        labels.validate(root, cases, holdout)

    development, held = map(labels.read_sessions, (cases, holdout))
    if development.keys() & held.keys():
        raise ValueError("开发与留出窗口重名")
    devices, splits, samples = {}, {}, []
    for sessions in (development, held):
        for name, rows in sessions.items():
            if labels.check_session(name, rows) not in labels.SUPERVISED:
                if sessions is held:
                    raise ValueError("留出集必须有真实标签")
                continue
            r = rows[0]
            matches = log_paths.matching_devices(root, r["path"])
            if len(matches) != 1:
                raise ValueError(f"{name} 必须唯一匹配一个设备目录")
            path = matches[0].resolve()
            group = r["group"]
            if splits.setdefault(group, sessions is held) != (sessions is held):
                raise ValueError(f"{group} 同时出现在开发集与留出集")
            if path not in devices:
                devices[path] = (group, [])
            if devices[path][0] != group:
                raise ValueError(f"{name} 同一采集不能跨组")
            devices[path][1].append((name, rows, sessions is held))

    for path, (group, windows) in devices.items():
        # Stream the capture once, including warm-up and ignored seconds. Never load kmsg.
        periods = [(floor(seconds(rows[0]["window_start"])), ceil(seconds(rows[0]["window_end"])))
                   for _, rows, _ in windows]
        active = {s for lo, hi in periods for s in range(lo, hi)}
        if len(active) != sum(hi - lo for lo, hi in periods):
            raise ValueError(f"{group} 同一采集的业务窗口重叠")
        if fields == COMPACT:
            series = ((t, np.asarray(x, np.float32)[COLUMNS] if x is not None else None, down)
                      for t, x, down in features(recordings(path)))
        else:
            series = context_rows(recordings(path), fields)
        history = {}
        for t, x, _ in window_rows(series, WINDOW):
            if t in active and x is not None:
                history[t] = x
        for (name, rows, test), (lo, hi) in zip(windows, periods):
            times = np.arange(lo, hi)
            y = np.stack([targets(times + h, rows) for h in HORIZONS], axis=1)
            count = len(samples)
            for t, label in zip(times, y):
                if t in history and label[0] >= 0:
                    samples.append((name, group, test, t, history[t], label))
            if len(samples) == count:
                raise ValueError(f"{name} 无可用的带标注 hilog 输入")
    if sum(not split for split in splits.values()) < 2 or not any(splits.values()):
        raise ValueError("至少需要两个开发组和一份独立留出集")
    return Dataset(*map(np.asarray, zip(*samples)), events=held, fields=fields)
