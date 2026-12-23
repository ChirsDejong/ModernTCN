"""导入一份 hilog，按生产复测 v2 生成逐秒 CSV、汇总 JSON 和离线看板。"""
import argparse
from collections import Counter
import csv
from datetime import datetime
from itertools import tee
import json
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .model import HERE
from .panel import observations, slow_flags, strategy_replay
from .predict import Predictor
from .rules import packet_rules
from .stream import EPOCH, SLOW_EVENTS, observed_features, recordings, seconds, wall


MODELS = ("modern_tcn", "hist_gbdt", "catboost")


def label_time(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo or stamp.microsecond % 1000:
        raise ValueError("标注请用手机本地时间，精确到毫秒")
    return (stamp - EPOCH).total_seconds()


def labels_for(path, window_start, window_end):
    """Three-column exports mark positive intervals only, unless reviewed bounds are explicit."""
    if bool(window_start) != bool(window_end) or (window_start and not path):
        raise ValueError("--window-start 和 --window-end 需配对使用并提供 --labels")
    if not path:
        return None, [], []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        keys = set(fields)
        if len(fields) != len(keys):
            raise ValueError("标注表存在重复列名")
        if not {"session", "start", "end"} <= keys or ("window_start" in keys) != ("window_end" in keys):
            raise ValueError("标注表需包含 session,start,end，核对范围需同时提供 window_start 和 window_end")
        rows = list(reader)
    if not rows or any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError("标注表为空或存在缺失、多余列")
    if len({r["session"] for r in rows}) != 1:
        raise ValueError("一次只导入一份日志对应的一个标注窗口")
    windows = {(label_time(r["window_start"]), label_time(r["window_end"])) for r in rows if "window_start" in r}
    if window_start:
        windows.add((label_time(window_start), label_time(window_end)))
    if len(windows) > 1:
        raise ValueError("CSV 和参数中的核对范围必须一致")
    window = next(iter(windows), None)
    events, ignored = [], []
    for row in rows:
        a, b = label_time(row["start"]), label_time(row["end"])
        if a >= b or (window and not window[0] <= a < b <= window[1]):
            raise ValueError("标注起止时间倒置或超出核对范围")
        tag = row.get("confidence", "high")
        if tag == "normal" and len(rows) == 1 and window == (a, b):
            return window, [], []
        if tag == "ignore":
            ignored.append((a, b))
        elif tag == "high":
            events.append((a, b))
        else:
            raise ValueError("只接受 high、ignore 或覆盖整个核对范围的单行 normal")
    if not events:
        raise ValueError("请提供卡顿标注或明确标为整段正常")
    merged = []
    for a, b in sorted(events):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return window, merged, ignored


def capture_spans(source, year):
    """Keep only model inputs and non-identifying observations. Split at recording gaps."""
    samples, primary = tee(observed_features(recordings(source, year=year)))
    rules = packet_rules((row[0], bucket) for row, bucket in primary)
    span = []
    for (row, b), (_, flags) in zip(samples, rules, strict=True):
        if span and row[0] > span[-1][0][0] + 5:
            yield span
            span = []
        hits = [bool(flags[k]) for k in ("zero", "sustained", "fast_rx")]
        span.append((row, b.get("main_disconnect"), b.get("report"), b.get("lag"),
                     len(b["polls"]), flags["combined"], hits, b.get("slow_events")))
    if span:
        yield span


def replay(model, span, index, window, events, ignored):
    lo, hi = span[0][0][0], span[-1][0][0] + 1
    n = hi - lo
    rows, reports, resets, outages = [], {}, set(), []
    p = dict(name=f"capture_{index}", title=f"导入日志 · {wall(lo)}", start=wall(lo), split="capture",
             truth=[-1]*n, states=[0]*n, events=[], rule_hits={}, slow_events={}, outage_seconds=outages,
             saved=[[*model.thresholds.tolist(), model.config["window"]]])
    for key in ("info", "report", "lag", "polls", "rules", "field_trial"):
        p[key] = [None]*n
    for row, reset, report, lag, polls, rule, hits, slow_events in span:
        t, x, down = row
        rows.append(row)
        i = t - lo
        if reset:
            resets.add(t)
        if report:
            reports[t] = report
        p["states"][i] = 2 if down else 1
        p["info"][i] = observations(x) if x is not None else None
        p["report"][i], p["lag"][i], p["polls"][i], p["rules"][i] = report, lag, polls, rule
        if slow_events:
            p["slow_events"][i] = slow_events
        if rule:
            p["rule_hits"][i] = hits
        if window and window[0] <= t and t+1 <= window[1]:
            p["truth"][i] = 0
    # A stall takes precedence when its boundary shares a second with an ignored interval.
    for intervals, tag in ((ignored, -1), (events, 1)):
        for a, b in intervals:
            if b <= lo or a >= hi:
                continue
            if tag == 1:
                p["events"].append([round(max(lo, a)-lo, 3), round(min(hi, b)-lo, 3), "manual"])
            for i in range(max(0, floor(a)-lo), min(n, ceil(b)-lo)):
                if p["states"][i]:
                    p["truth"][i] = tag
    fixed, p["strategy"], p["trees"] = strategy_replay(
        model, rows, lo, hi, resets, outage_seconds=outages, reports=reports, field_trial=p["field_trial"])
    p["live"] = [fixed]
    p["slow"] = slow_flags(p)
    return p


def export_seconds(panels, path):
    totals = {name: Counter() for name in MODELS}
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "truth", "state", "polls", "qoeLevel", "qoe_slow", "rx_Bps", "rx_pps",
                         "tx_pps", "rtt", "app_rtt", "rssi"] +
                        [f"{m}_{v}" for m in MODELS for v in ("score", "threshold", "stalled", "reason")] +
                        ["qoe_received_ms", "app_slow_ms"])
        for p in panels:
            lo = seconds(p["start"])
            for k, trial in enumerate(p["field_trial"]):
                truth, report, info = p["truth"][k], p["report"][k], p["info"][k]
                state = "scored" if trial else "down" if p["states"][k] == 2 else "unknown"
                row = [wall(lo+k), truth if truth >= 0 else None, state, p["polls"][k],
                       report[1] if report else None, p["slow"][k], *(info[:6] if info else [None]*6)]
                for name, count in totals.items():
                    if trial is None:
                        row.extend([None]*4)
                        continue
                    bad, cut, why = trial[name]
                    scores = p["live"][0] if name == "modern_tcn" else p["trees"][name]["rows"]
                    row.extend([scores[k][0], cut, int(bad) if bad is not None else None, why])
                    if bad is None:
                        continue
                    count["scored_seconds"] += 1
                    count["alarms"] += bad
                    if truth >= 0:
                        outcome = ("tp" if bad else "fn") if truth else ("fp" if bad else "tn")
                        count[outcome] += 1
                stamps = p["slow_events"].get(k, {})
                writer.writerow(row + [stamps.get(key) for key in SLOW_EVENTS])
            for a, b, _ in p["events"]:
                event = p["field_trial"][floor(a):ceil(b)]
                for name, count in totals.items():
                    valid = [v[name][0] for v in event if v and v[name][0] is not None]
                    count["covered_events"] += bool(valid)
                    count["hit_events"] += any(valid)
    metrics = {}
    for name, c in totals.items():
        n, m = c["tp"] + c["fn"], c["tn"] + c["fp"]
        metrics[name] = dict(scored_seconds=c["scored_seconds"], alarms=c["alarms"],
                             covered_events=c["covered_events"], hit_events=c["hit_events"],
                             tp=c["tp"] if n else None, fn=c["fn"] if n else None,
                             tn=c["tn"] if m else None, fp=c["fp"] if m else None,
                             recall=c["tp"]/n if n else None, false_positive_rate=c["fp"]/m if m else None)
    return dict(profile="field_trial_v2", start=panels[0]["start"],
                end=wall(seconds(panels[-1]["start"]) + len(panels[-1]["truth"])),
                seconds=sum(len(p["truth"]) for p in panels),
                labelled_seconds=sum(t >= 0 for p in panels for t in p["truth"]),
                events=sum(len(p["events"]) for p in panels), models=metrics)


def run(source, out, *, labels=None, year=None, window_start=None, window_end=None):
    """Read one capture and publish all outputs together after validation."""
    window, events, ignored = labels_for(labels, window_start, window_end)
    model = Predictor()
    panels = [replay(model, span, j, window, events, ignored)
              for j, span in enumerate(capture_spans(source, year), 1)]
    if not any(any(p["field_trial"]) for p in panels):
        raise ValueError("未发现可推理的主 Wi-Fi SignalPoll，请核对日志时间、主接口与收发计数")
    spans = [(seconds(p["start"]), seconds(p["start"])+len(p["truth"])) for p in panels]
    if window and not spans[0][0] <= window[0] < window[1] <= spans[-1][1]:
        raise ValueError("核对范围超出日志，请检查设备时间与年份")
    if any(not any(lo <= a < b <= hi for lo, hi in spans) for a, b in events):
        raise ValueError("标注或核对范围超出日志、跨越日志断档，请检查设备时间与年份")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    template = (HERE / "panel_template.html").read_text(encoding="utf-8")
    data = json.dumps(panels, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        summary = export_seconds(panels, staging / "seconds.csv")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (staging / "replay.html").write_text(template.replace("/*DATA*/", data), encoding="utf-8")
        inputs = {Path(p).resolve() for p in (source, labels) if p}
        if any((out / f.name).resolve() in inputs for f in staging.iterdir()):
            raise ValueError("输出与输入文件同名，请选择其他输出目录")
        for name in ("seconds.csv", "replay.html", "summary.json"):
            (staging / name).replace(out / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="LOG_*、hilog 目录或一份解压后的日志文件")
    parser.add_argument("--out", type=Path, required=True, help="输出目录，重跑更新本轮三个结果文件")
    parser.add_argument("--labels", type=Path, help="标注工具导出的单窗口 CSV")
    parser.add_argument("--year", type=int, help="文件名不含标准日期时的年份")
    parser.add_argument("--window-start", help="已完整核对范围的开始时间，例 2026-12-21 12:01:59")
    parser.add_argument("--window-end", help="已完整核对范围的结束时间，不含该时刻")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(**vars(args)), ensure_ascii=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
