"""Optional causal threshold adjustment for the two hilog outputs."""
import csv
from collections import deque
from itertools import groupby, takewhile
from math import log, log1p
from statistics import median

import numpy as np

from .field_trial import warming_up
from .model import window_rows
from .outage import outage_hint
from .panel import observations
from .rules import LOW_RX
from .stream import FUSED, FeatureState, primary, seconds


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
        self.low_traffic = False
        self.hold_left = 0

    def reset(self, t):
        self.rows.clear()
        self.reset_at = t
        self.ready = False
        self.hold_left = 0

    def observe(self, t, x, down, *, calibrate=False):
        # A disconnect followed by a reconnect in one bucket still breaks calibration.
        info = None
        if x is not None and t != self.reset_at and not x[-1, FUSED.index("disconnect")]:
            info = observations(x[-1])
        return self.update(t, info, down, calibrate=calibrate)

    def cuts(self, base, t, x, down):
        context = self.observe(t, x, down, calibrate=True)
        cuts = thresholds(base, context)
        # The archived study uses the original context. A few background packets
        # above a zero baseline should not look like a download recovering.
        if self.ready and self.low_traffic:
            cuts[0] = thresholds(base, (0., *context[1:]))[0]
        return cuts

    def decide(self, x, scores, cuts):
        """Keep a recent alarm only while requests continue with very little data back."""
        if warming_up(x):
            return "warming", False, False
        bad, forecast = scores >= cuts
        held = False
        if bad:
            self.hold_left = 6
        elif self.hold_left and len(self.rows) >= 4:
            recent = x[-4:]
            valid = recent[:, FUSED.index("has_delta")] == 1
            # Allow one missed poll, never a link change or counter reset.
            held = bool(valid.sum() >= 3 and np.all(valid | (recent[:, FUSED.index("poll_age")] > 0))
                        and not recent[:, FUSED.index("wpa")].any()
                        and np.all(recent[valid, FUSED.index("rx")] < log1p(LOW_RX))
                        and np.count_nonzero(recent[valid, FUSED.index("tx_pps")] > 0) >= 2)
            self.hold_left = self.hold_left - 1 if held else 0
        else:
            self.hold_left = 0
        return "bad" if bad or held else "good", bool(forecast), held

    def has_outage(self, window):
        # The fixed model window may still contain observations before a link reset.
        return len(self.rows) >= 6 and outage_hint(window[-len(self.rows):], FUSED)

    def update(self, t, info, down=False, *, calibrate=True):
        self.ready = False
        if self.last is None or t != self.last + 1 or down or info is None:
            self.rows.clear()
            self.hold_left = 0
        self.last = t
        if down or info is None:
            return (0., 0., 0.)
        # Same units as panel.observations. Missing deltas are not zero traffic.
        rx, pps, _, rtt, _, rssi = info[:6]
        self.rows.append((rx, pps, rtt, rssi))
        if not calibrate or len(self.rows) < 13 or rx is None:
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
        self.low_traffic = all(median(v[0] for v in part if v[0] is not None) < LOW_RX
                               for part in (past, recent))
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


def episodes(rows, events, *, screen_events=False):
    # Apply only actions already known at the close of this second. A wake does not imply play.
    pending = deque(events)
    screen = playing = None
    restart = previous = None
    for t, bucket in rows:
        if screen_events:
            if previous is not None and t != previous + 1:
                screen = restart = None
            previous = t
            # Multiple Wi-Fi services can report the same transition out of order.
            for ms, event in sorted(bucket.get("screen", ()), key=lambda item: item[0]):
                pending.append((t + ms / 1000, event))
        while pending and pending[0][0] < t + 1:
            at, event = pending.popleft()
            if event in ("screen_on", "screen_off"):
                # A first ON snapshot does not establish a previous OFF period.
                if event == "screen_on" and (screen is False or (not screen_events and screen is None)):
                    restart = at
                screen = event == "screen_on"
            else:
                if event == "play" and not playing:
                    restart = at
                playing = event == "play"
        reason = "用户暂停" if playing is False else "灭屏" if screen is False else None
        if screen_events and restart is not None and restart >= t and not reason:
            # Only polls carry individual timestamps. Drop mixed-second auxiliary data on wake.
            polls = [p for p in bucket["polls"] if p[1] >= restart]
            bucket = dict(polls=polls, ai={}, rtts=[], down=bucket.get("down", False))
        yield (reason, restart), (t, bucket)


def output(model, rows, start=None, end=None, events=(), *, screen_events=False, assist=False):
    # Restart counter differences, the TCN window and the calibration history together.
    if screen_events and events:
        raise ValueError("屏幕日志和操作表不能同时使用")
    if end is not None:
        rows = takewhile(lambda row: row[0] < end, rows)
    # Link state spans screen changes. In particular a wake cannot reconnect Wi-Fi.
    actions = episodes(primary(rows), events, screen_events=screen_events)
    for (reason, restart), group in groupby(actions, key=lambda r: r[0]):
        stream = (row for _, row in group)
        yield from _episode(model, stream, start, reason, restart, assist)


def _episode(model, rows, start, reason, restart, assist):
    history = History()
    features = FeatureState()
    samples = (features.update(t, bucket, on_disconnect=history.reset) for t, bucket in rows)
    first = None
    for t, x, down in window_rows(samples, model.config["window"]):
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
        state, forecast, held = history.decide(x, scores, cuts)
        if state == "warming":
            now = future = "未知"
            reason_text = "起始采样"
        else:
            now, future = "差" if state == "bad" else "好", "差" if forecast else "好"
            reason_text = "持续低收包" if held else "动态阈值实验"
            if assist and state == "good" and history.has_outage(x):
                now, reason_text = "差", "AP 断流补报"
        yield t, (now, f"{scores[0]:.6f}", future, f"{scores[1]:.6f}", reason_text, 0,
                  *(f"{v:.6f}" for v in cuts))
