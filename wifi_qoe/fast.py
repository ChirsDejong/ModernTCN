"""Emit a provisional wlan0 receive-rate hint on poll arrival. No ML runtime required."""
import argparse
import csv
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

from .fast_rx import FastRx
from .stream import FeatureState, buckets, file_streams, wall


class ImmediateRx:
    def __init__(self, emit):
        self.emit = emit
        self.down = False
        self._reset()

    def _reset(self):
        self.rule = FastRx()
        self.latest = self.previous = self.baseline = None
        self.samples = deque()
        self.frequent = False

    def __call__(self, t, line, bucket):
        at = line[:18].decode("ascii", errors="replace")
        if bucket.get("connected") is False:
            if not self.down:
                self.emit(at, None, None, None, "已断开")
            self.down = True
            self._reset()
            return
        if not bucket["polls"]:
            return
        link, ts, _, counts, main = bucket["polls"][-1]
        if self.latest and ts <= self.latest[1]:
            return  # matching AI counter line after the already emitted poll
        same = self.latest and self.latest[0] == link and t - int(self.latest[1]) <= 4
        if not (main or same or counts[:4] in bucket["ai"]):
            return
        if not same or any(n < p for n, p in zip(counts, self.latest[2])):
            self._reset()
        elif t != int(self.latest[1]):
            self.previous = self.latest
        self.latest = link, ts, counts
        self.down = False
        bps = pps = None
        # At 10 Hz the previous second's final poll can be only 100 ms old.
        while self.samples and ts - self.samples[0][1] > 1.5:
            self.samples.popleft()
        self.samples.append(self.latest)
        self.frequent = FeatureState.frequent(self.samples)
        self.baseline = self.previous
        if self.frequent and self.previous:
            self.baseline = min(self.samples, key=lambda row: abs(ts - row[1] - 1))
        if self.baseline:
            dt = ts - self.baseline[1]
            if 0.75 <= dt <= 1.5:
                delta = [a-b for a, b in zip(counts, self.baseline[2])]
                bps, pps = delta[0]/dt, delta[2]/dt
        _, hint = self.rule.update(t, bps, pps, bps is not None)
        status = "数据不足" if hint is None else "持续低速" if hint else "未触发"
        self.emit(at, ts, bps, pps, status)


def run(streams, emit):
    # The callback fires inside the line parser, before requesting the next record.
    for _ in buckets(streams, "hilog", on_signal=ImmediateRx(emit)):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="单台设备目录、hilog 目录、单文件或 -")
    parser.add_argument("--year", type=int, default=datetime.now().year)
    args = parser.parse_args()
    if args.input == "-":
        streams = [(sys.stdin.buffer, args.year)]
    else:
        path = Path(args.input)
        if (path / "hilog").is_dir():
            path = path / "hilog"
        streams = file_streams(path, "hilog.*.txt", args.year)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("触发日志时间", "轮询时间", "接收字节每秒", "接收包每秒", "主接口提示"))

    def emit(at, ts, bps, pps, status):
        poll = "" if ts is None else f"{wall(ts)}.{round(ts % 1 * 1000):03d}"
        writer.writerow((at, poll, "" if bps is None else round(bps),
                         "" if pps is None else round(pps, 2), status))
        sys.stdout.flush()

    try:
        run(streams, emit)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
