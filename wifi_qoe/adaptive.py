"""Optional causal threshold adjustment for the two hilog outputs."""
import csv
from collections import deque
from itertools import groupby, takewhile
from math import log, log1p
from statistics import median

import numpy as np

from .model import window_rows
from .panel import observations
from .stream import FUSED, features, seconds


# Rows: now, +3 s. Columns: receive drop, RTT rise, persistently weak signal.
WEIGHTS = np.array([[0.15, 0.15, 0.30], [0.10, 0.05, 0.05]])


def thresholds(base, context, weights=WEIGHTS):
    shift = np.clip(np.asarray(context) @ weights.T, -0.30, 0.30)
    return np.clip(base - shift, 0.0, 1.0)


class History:
    """One stream. Compare the latest three observations to the preceding minute."""
    def __init__(self):
        self.rows = deque(maxlen=63)
        self.last = None
        self.reset_at = None
        self.ready = False

    def reset(self, t):
        self.rows.clear()
        self.reset_at = t
        self.ready = False

    def cuts(self, base, t, x, down):
        # A disconnect followed by a reconnect in one bucket still breaks calibration.
        info = None
        if x is not None and t != self.reset_at and not x[-1, FUSED.index("disconnect")]:
            info = observations(x[-1])
        context = self.update(t, info, down)
        return thresholds(base, context)

    def update(self, t, info, down=False):
        self.ready = False
        if self.last is None or t != self.last + 1 or down or info is None:
            self.rows.clear()
        self.last = t
        if down or info is None:
            return (0., 0., 0.)
        # Same units as panel.observations. Missing deltas are not zero traffic.
        rx, pps, _, rtt, _, rssi = info[:6]
        self.rows.append((rx, pps, rtt, rssi))
        if len(self.rows) < 13 or rx is None:
            return (0., 0., 0.)
        rows = list(self.rows)
        past, recent = rows[:-3], rows[-3:]

        def change(col):
            a = [log1p(v[col]) for v in past if v[col] is not None]
            b = [log1p(v[col]) for v in recent if v[col] is not None]
            if len(a) >= 10 and len(b) >= 2:
                return (median(b) - median(a)) / log(4)
            return None

        speed, packets, delay = map(change, range(3))
        if speed is None or packets is None:
            return (0., 0., 0.)
        self.ready = True
        drop = -(speed + packets) / 2
        signal = (median(v[3] for v in past) + 65) / 10
        return (max(-1., min(1., drop)), max(-1., min(1., delay or 0.)), max(-1., min(0., signal)))


def read_activity(path):
    """Explicit foreground-video actions only. Buffering and audio pauses are not user actions."""
    events = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["time", "event"]:
            raise ValueError("操作表需要 time,event 两列")
        for row in reader:
            t, event = seconds(row["time"]), row["event"]
            if event not in ("screen_off", "screen_on", "pause", "play"):
                raise ValueError(f"未知操作 {event}")
            if events and t < events[-1][0]:
                raise ValueError("操作表需要按时间排序")
            events.append((t, event))
    return events


def episodes(rows, events):
    # Apply only actions already known at the close of this second. A wake does not imply play.
    pending = deque(events)
    screen = playing = None
    restart = None
    for t, bucket in rows:
        while pending and pending[0][0] < t + 1:
            at, event = pending.popleft()
            if event in ("screen_on", "screen_off"):
                if event == "screen_on" and not screen:
                    restart = at
                screen = event == "screen_on"
            else:
                if event == "play" and not playing:
                    restart = at
                playing = event == "play"
        reason = "用户暂停" if playing is False else "灭屏" if screen is False else None
        yield (reason, restart), (t, bucket)


def output(model, rows, start=None, end=None, events=()):
    # Restart counter differences, the TCN window and the calibration history together.
    if end is not None:
        rows = takewhile(lambda row: row[0] < end, rows)
    for (reason, restart), group in groupby(episodes(rows, events), key=lambda r: r[0]):
        stream = (row for _, row in group)
        yield from _episode(model, stream, start, reason, restart)


def _episode(model, rows, start, reason, restart):
    history = History()
    first = None
    for t, x, down in window_rows(features(rows, on_disconnect=history.reset), model.config["window"]):
        if first is None and x is not None and not down:
            first = t
        if start is not None and t < start:
            continue
        if not down and reason:
            yield t, ("不评估", "", "不评估", "", reason, 0, "", "")
            continue
        cuts = history.cuts(model.thresholds, t, x, down)
        if down or x is None:
            yield t, ("差" if down else "未知", "", "未知", "", "已断开" if down else "数据不足", 0, "", "")
            continue
        if restart is not None and t < first + 2:
            yield t, ("未知", "", "未知", "", "恢复采样", 0, "", "")
            continue
        scores = model.score(x)
        row = []
        for score, cut in zip(scores, cuts):
            row.extend(("差" if score >= cut else "好", f"{score:.6f}"))
        yield t, (*row, "动态阈值实验", 0, *(f"{v:.6f}" for v in cuts))
