"""Bundle recorded decisions and labels into a self-contained offline replay."""
import argparse
import csv
import json
from collections import defaultdict
from math import ceil, expm1, floor
from pathlib import Path

import numpy as np
import torch

from .data import cases, device_path, level_of, targets
from .model import HERE, window_rows
from .predict import Predictor, timed_score
from .prepare import cache_name
from .stream import FUSED, seconds, wall

MODES = ("hilog", "fused", "framework")
TITLES = {
    "outage": "12 月 17 日 · 实盘断网",
    "ecnu_roam_pm_video": "华师大 · Mate90 PM 漫游直播",
    "ecnu_roam_video": "华师大 · Mate90 漫游直播",
    "ecnu_live": "华师大 · 漫游直播", "ecnu_weak": "华师大 · 弱场短视频",
    "fudan": "复旦 · 漫游直播", "fudan_patch": "复旦 · 补丁机漫游直播",
    "sjtu": "上海交大 · 食堂短视频", "shu_game": "上海大学 · 游戏时延",
    "ecnu_roam": "华师大 · Mate90 漫游耗时", "ecnu_roam_pm": "华师大 · Mate90 PM 漫游耗时",
    **{f"{k}_w{i}": f"{label} · 窗口 {i}" for k, label, n in
       (("taobao", "淘宝直播", 2), ("xt2", "XT2 供数核查", 6), ("dns", "域名解析", 4))
       for i in range(1, n+1)},
}


def observations(x):
    if not np.isfinite(x[0]):
        return None
    d = dict(zip(FUSED, x))
    def original(key, available):
        return round(expm1(d[key])) if available else None
    return [original("rx", d["has_delta"]), original("rx_pps", d["has_delta"]),
            original("tx_pps", d["has_delta"]), original("rtt", d["rtt"]),
            original("app_rtt", d["app_rtt"]), int(d["rssi"]), int(d["load"]),
            int(d["scan"]), int(d["wpa"]), int(d["poll_age"]), int(d["k_station"])]


def read_scores(results, mode):
    scores = defaultdict(dict)
    for prefix in ("", "dec_"):
        with (results / f"{prefix}{mode}.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                scores[r["session"]][int(seconds(r["second"]))] = [
                    float(r["score"]), int(r["bad"]), float(r["score_3s"]), int(r["bad_3s"])]
    return scores


def replay(model, rows, lo, hi):
    """Measure the same individual CPU calls used by live monitoring."""
    output = [None] * (hi - lo)
    for t, window, down in window_rows(rows, model.config["window"]):
        if t < lo:
            continue
        if t >= hi:
            break
        if down:
            output[t-lo] = [None, 1, None, None, None]
        elif window is not None:
            score, elapsed = timed_score(model, window)
            flag = score >= model.thresholds
            output[t-lo] = [round(float(score[0]), 6), int(flag[0]),
                            round(float(score[1]), 6), int(flag[1]), elapsed]
    return output


def strategy_replay(model, rows, lo, hi, resets, *, preheated=False):
    """Compute the live and fixed decisions from the same hilog call for each second."""
    from .adaptive import History
    from .live_stream import frames

    history = History()

    def stream():
        for row in rows:
            if row[0] in resets:
                history.reset(row[0])
            yield row

    fixed, strategy = [None] * (hi-lo), [None] * (hi-lo)
    for r in frames(stream(), model, None if preheated else lo, hi, history):
        i = int(seconds(r["time"])) - lo
        if i < 0:
            continue
        if r["state"] == "down":
            fixed[i] = [None, 1, None, None, None]
        if r["score"] is not None:
            fixed[i] = [r["score"], int(r["fixed_bad"]), r["future"], int(r["fixed_forecast"]), r["infer_ms"]]
        if r["state"] in ("good", "bad"):
            strategy[i] = [r["score"], int(r["state"] == "bad"), r["future"], int(r["forecast"]),
                           r["infer_ms"], r["threshold"], r["future_threshold"], r["held"]]
    return fixed, strategy


def half_view(records, rows):
    """Point-in-time truth at each actual decision boundary, not a second-overlap label."""
    start, end = min(records), max(records)
    times = np.arange(start, end + 0.25, 0.5)
    truth = np.zeros(len(times), dtype=int)
    events = []
    for tag in ("ignore", "high"):
        for r in rows:
            if r["confidence"] != tag:
                continue
            a, b = seconds(r["start"]), seconds(r["end"])
            truth[(times > a) & (times <= b)] = 1 if tag == "high" else -1
            if tag == "high":
                events.append([round((a-start)*2, 3), round((b-start)*2, 3), r["kind"]])
    return dict(start=wall(start) + (".500" if start % 1 else ".000"),
                truth=truth.tolist(), rows=[records.get(t) for t in times], events=sorted(events))


def bundle(root, results, cases_file="cases.csv", holdout_file="holdout.csv"):
    models = [Predictor(mode, results) for mode in MODES]
    scores = [read_scores(results, mode) for mode in MODES]
    runs = [json.loads((results / f"{m}.json").read_text(encoding="utf-8")) for m in MODES]
    rx, relative = defaultdict(dict), defaultdict(dict)
    if (results / "rx_seconds.csv").is_file():
        with (results / "rx_seconds.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rx[row["session"]][int(seconds(row["second"]))] = [
                    float(row[k]) if row[k] else None
                    for k in ("recent_app_Bps", "recent_share", "steady_slow")]
    if (results / "relative_dec.csv").is_file():
        rel = json.loads((results / "relative.json").read_text(encoding="utf-8"))
        with (results / "relative_dec.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                relative[row["session"], row["profile"]][int(seconds(row["second"]))] = [
                    float(row["score"]), int(row["bad"]), float(row["score_3s"]), int(row["bad_3s"])]
    half = defaultdict(dict)
    if (results / "half_second.csv").is_file():
        with (results / "half_second.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                half[row["session"]][seconds(row["decision_time"])] = [
                    float(row["score"]) if row["score"] else None, int(row["bad"]),
                    float(row["score_3s"]) if row["score_3s"] else None,
                    int(row["bad_3s"]) if row["bad_3s"] else None]
    panels = []
    files = [(holdout_file, True), (cases_file, False)]
    if cases_file == "cases.csv" and holdout_file == "holdout.csv" and (Path(root) / "实盘数据").is_dir():
        files.append(("outage.csv", True))
    for filename, held in files:
        for name, rows in cases(filename).items():
            r = rows[0]
            lo, hi = floor(seconds(r["window_start"])), ceil(seconds(r["window_end"]))
            level = level_of(rows)
            split = "field" if filename == "outage.csv" else "holdout" if held else "cv" if level == "high" else level
            device = device_path(root, r["path"])
            with np.load(cache_name(device, root)) as f:
                if tuple(f["fields"]) != FUSED:
                    raise ValueError("特征已变，请重新提取")
                ts, x, down = f["t"], f["x"], f["down"]
                resets = set(f["resets"]) if "resets" in f else set()
                fast, qoe, reports, polls, lag, rules = {}, {}, {}, {}, {}, {}
                if "quick" in f:
                    fast = {int(t): obs.tolist() for t, obs in zip(ts, f["quick"]) if lo <= t < hi and obs[0] >= 0}
                if "qoe" in f:
                    qoe = {int(t): [int(ms), int(slow), int(score) if score >= 0 else None]
                           for t, (ms, slow, score) in zip(ts, f["qoe"]) if lo <= t < hi and ms >= 0}
                if "report" in f:
                    reports = {int(t): report.tolist() for t, report in zip(ts, f["report"])
                               if lo <= t < hi and report[0] >= 0}
                if "polls" in f:
                    polls = {int(t): int(count) for t, count in zip(ts, f["polls"]) if lo <= t < hi}
                if "lag" in f:
                    lag = {int(t): v.tolist() for t, v in zip(ts, f["lag"]) if lo <= t < hi and v[1]}
                if "rules" in f:
                    rules = {int(t): int(v) for t, v in zip(ts, f["rules"]) if lo <= t < hi and v >= 0}
            # Twelve prior valid deltas are already included in the feature cache.
            keep = (ts >= lo - max(m.config["window"] for m in models)) & (ts < hi)
            if split == "field":
                keep = ts < hi  # As in continuous monitoring, calibrate before the video starts.
            raw = [(int(t), v if np.isfinite(v[0]) else None, bool(d))
                   for t, v, d in zip(ts[keep], x[keep], down[keep])]
            info = [None] * (hi-lo)
            states = [0] * (hi-lo)
            for t, v, lost in raw:
                if t >= lo:
                    info[t-lo] = observations(v) if v is not None else None
                    states[t-lo] = 2 if lost else 1
            timeline = np.arange(lo, hi)
            truth = targets(timeline, rows) if level == "high" else np.full(len(timeline), -1)
            if level == "proxy":
                truth[:] = 0
            events = []
            for e in rows:
                if e["confidence"] in ("ignore", "normal"):
                    continue
                a, b = seconds(e["start"]), seconds(e["end"])
                if level in ("probe", "proxy"):
                    truth[(timeline+1 > a) & (timeline < b)] = 1
                events.append([round(a-lo, 3), round(b-lo, 3), e["kind"]])
            group = r["group"] if split == "cv" else "refit"
            configs = []
            for run in runs:
                chosen = run["folds"][group]["chosen"]
                cfg = run["configs"][chosen["trial"]]
                configs.append([*chosen["thresholds"], cfg["window"]])
            studies = {}
            for profile in ("site_limit", "pooled"):
                if (name, profile) in relative:
                    studies[profile] = dict(
                        config=[v["threshold"] for v in rel[profile]["november"]] + [15],
                        rows=[relative[name, profile].get(t) for t in timeline])
            archived = [[mode[name].get(t) for t in timeline] for mode in scores]
            fixed, strategy = strategy_replay(models[0], raw, lo, hi, resets, preheated=split == "field")
            panels.append(dict(studies=studies, fast=[fast.get(t) for t in timeline],
                               qoe=[qoe.get(t) for t in timeline], report=[reports.get(t) for t in timeline],
                               lag=[lag.get(t) for t in timeline],
                               rules=[rules.get(t) for t in timeline],
                               polls=[polls.get(t) for t in timeline],
                               half=half_view(half[name], rows) if name in half else None,
                               rx=[rx[name].get(t) for t in timeline],
                               name=name, title=TITLES.get(name, name), start=wall(lo), split=split,
                               truth=truth.astype(int).tolist(), events=sorted(events),
                               info=info, states=states, config=configs,
                               saved=[[m.thresholds[0], m.thresholds[1], m.config["window"]] for m in models],
                               cv=archived, strategy=strategy,
                               live=[fixed, *(replay(m, raw, lo, hi) for m in models[1:])]))
    panels.sort(key=lambda c: (["holdout", "field", "cv", "proxy", "probe"].index(c["split"]),
                               c["name"] != "ecnu_roam_pm_video", c["start"]))
    return panels


def build(root, results, cases_file="cases.csv", holdout_file="holdout.csv"):
    torch.set_num_threads(1)
    data = bundle(root, results, cases_file, holdout_file)
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = (HERE / "panel_template.html").read_text(encoding="utf-8")
    path = results / "replay.html"
    path.write_text(template.replace("/*DATA*/", text), encoding="utf-8")
    print(f"{len(data)} 个回放窗口 · {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    build(parser.parse_args().root, HERE / "results")
