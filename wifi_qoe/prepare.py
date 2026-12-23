"""Extract once per device. Cache only timestamps and numerical measurements."""
import argparse
import json
from itertools import tee
from pathlib import Path

import numpy as np

from . import log_paths
from .fast import ImmediateRx
from .rules import packet_rules
from .stream import FUSED, SLOW_EVENTS, observed_features, recordings, wall


WORK = Path(__file__).parent / "work"


def cache_name(device, root):
    import hashlib
    if device.parent == log_paths.DEMO:
        return WORK / f"demo-{device.name}.npz"
    relative = device.absolute().relative_to(Path(root).resolve())
    key = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]
    return WORK / (key + ".npz")


def extract(root):
    root = log_paths.replay_root(root)
    if root == log_paths.DEMO:
        print("正在使用随仓演示切片，缓存与原始日志隔离，不用于训练。")
    WORK.mkdir(exist_ok=True)
    if root == log_paths.DEMO:
        index = json.loads((root / "index.json").read_text(encoding="utf-8-sig"))
        devices = sorted({d for pattern in index["devices"] for d in log_paths.matching_devices(root, pattern)})
    else:
        devices = sorted({p.parent.parent for p in root.rglob("hilog.*.txt") if p.parent.name == "hilog"})
    if not devices:
        raise FileNotFoundError(f"未找到 hilog/hilog.*.txt 摘录目录 {root}")
    for device in devices:
        kernel = device / "kmsg"
        # Separate evidence for replay. It never enters the model's input tensor.
        updates = {}

        def receive(at, ts, bps, pps, status):
            if ts is not None and bps is not None:
                updates[int(ts)] = (int(at[15:18]), int(status == "持续低速"))

        rows = recordings(device, kernel if any(kernel.glob("hilog_kmsg.*")) else None,
                          on_signal=ImmediateRx(receive))
        times, values, down, qoe, reports, polls, lag = [], [], [], [], [], [], []
        slow_events = []
        observations, primary = tee(observed_features(rows))
        decisions = packet_rules((row[0], bucket) for row, bucket in primary)
        rules, rule_hits, resets = [], [], []
        for ((t, x, disconnected), bucket), (_, flags) in zip(observations, decisions, strict=True):
            if bucket.get("main_disconnect"):
                resets.append(t)  # Even if the interface also reconnected within this second.
            rules.append(-1 if flags["combined"] is None else flags["combined"])
            rule_hits.append([bool(flags[key]) for key in ("zero", "sustained", "fast_rx")])
            polls.append(len(bucket["polls"]))
            ms, slow, score = bucket.get("qoe", (-1, -1, None))
            qoe.append((ms, slow, -1 if score is None else score))
            reports.append(bucket.get("report", (-1, -1)))
            lag.append(bucket.get("lag", (-1, 0)))
            events = bucket.get("slow_events", {})
            slow_events.append([events.get(key, -1) for key in SLOW_EVENTS])
            down.append(disconnected)
            times.append(t)
            values.append([np.nan] * len(FUSED) if x is None else x)
        x = np.asarray(values, dtype=np.float32)
        if not times or not np.isfinite(x[:, 0]).any():
            raise ValueError(f"{device.name} 没有可解析的 SignalPoll")
        dest = cache_name(device, root)
        quick = np.array([updates.get(t, (-1, -1)) for t in times], dtype=np.int16)
        np.savez_compressed(dest, t=times, x=x, down=down, fields=FUSED, quick=quick, resets=resets,
                            qoe=np.asarray(qoe, dtype=np.int16), report=np.asarray(reports, dtype=np.int16),
                            slow_events=np.asarray(slow_events, dtype=np.int16),
                            lag=np.asarray(lag, dtype=np.int16), polls=polls, rules=np.asarray(rules, dtype=np.int8),
                            rule_hits=np.asarray(rule_hits, dtype=bool))
        print(dest.stem, wall(times[0]), wall(times[-1]), "observed", len(times),
              "valid", np.isfinite(x[:, 0]).sum(), "k_station", np.nansum(x[:, FUSED.index("k_station")]),
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    extract(parser.parse_args().root)
