"""Bundle recorded decisions and labels into a self-contained offline replay."""
import argparse
import csv
import json
from collections import defaultdict
from math import ceil, expm1, floor
from pathlib import Path

import numpy as np
import torch

from wifi_models.trees import RESULTS as TREE_RESULTS, dashboard_models
from . import log_paths
from .data import cases, device_path, level_of, targets
from .field_trial import trial_frame
from .model import HERE, window_rows
from .predict import Predictor, timed_score
from .prepare import cache_name
from .stream import FUSED, SLOW_EVENTS, qoe_slow, seconds, wall

MODES = ("hilog",)
TITLES = {
    "outage": "12 月 17 日 · 实盘断网",
    "ap_1221": "12 月 21 日 · AP 断网",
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


def tree_archive():
    """Only for the original labeled sessions. Scores were made out of group or on holdout."""
    models = dashboard_models()
    scores = {name: {} for name in models}
    with np.load(TREE_RESULTS / "tree_scores.npz", allow_pickle=False) as f:
        keys = list(zip(f["session"].tolist(), f["time"].tolist(), strict=True))
        for name, model in models.items():
            if f["seed"] != model.params["seed"]:
                raise ValueError(f"{name} 回测分数和模型的种子不同")
            p = f[name]
            flags = (p >= model.thresholds).astype(int)
            for key, (a, b), (bad, forecast) in zip(keys, p.tolist(), flags.tolist(), strict=True):
                scores[name][key] = [round(a, 6), bad, round(b, 6), forecast]
    return scores


def slow_flags(panel):
    return [{"1": 1, "0": 0, "NA": None}[qoe_slow(report, lag)]
            for report, lag in zip(panel["report"], panel["lag"], strict=True)]


def strategy_replay(model, rows, lo, hi, resets, *, preheated=False, outage_seconds=None,
                    reports=None, field_trial=None):
    """Compare the fixed dashboard and historical strategy using identical model scores."""
    from .adaptive import History
    from .live_stream import frames

    history = History()

    def stream():
        for row in rows:
            if row[0] in resets:
                history.reset(row[0])
            yield row

    fixed, strategy = [None] * (hi-lo), [None] * (hi-lo)
    trees = {name: dict(config=[*tree.thresholds.tolist(), tree.window], rows=[None] * (hi-lo))
             for name, tree in dashboard_models().items()}
    for r in frames(stream(), model, None if preheated else lo, hi, history, adaptive=True):
        i = int(seconds(r["time"])) - lo
        if i < 0:
            continue
        if outage_seconds is not None and r.get("outage_hint"):
            outage_seconds.append(i)
        if field_trial is not None and r["score"] is not None:
            field_trial[i] = trial_frame(r, model.thresholds[0], reports.get(lo + i))
        for name, p in r.get("trees", {}).items():
            trees[name]["rows"][i] = [p["score"], int(p["bad"]), p["future"], int(p["forecast"]), p["infer_ms"]]
        if r["state"] == "warming":
            fixed[i] = [r["score"], None, r["future"], None, r["infer_ms"]]
        elif r["state"] in ("good", "bad"):
            fixed[i] = [r["score"], int(r["fixed_bad"]), r["future"], int(r["fixed_forecast"]), r["infer_ms"]]
            strategy[i] = [r["score"], int(r["state"] == "bad"), r["future"], int(r["forecast"]),
                           r["infer_ms"], r["threshold"], r["future_threshold"], r["held"]]
    return fixed, strategy, trees


def bundle(root, results, cases_file="cases.csv", holdout_file="holdout.csv"):
    model = Predictor("hilog", results)
    scores = read_scores(results, "hilog")
    run = json.loads((results / "hilog.json").read_text(encoding="utf-8"))
    panels = []
    files = [(holdout_file, True), (cases_file, False)]
    original = cases_file == "cases.csv" and holdout_file == "holdout.csv" and results == HERE / "results"
    tree_scores = tree_archive() if original else {}
    if original:
        files.append(("ap_1221.csv", True))
    if original and (Path(root) / "实盘数据").is_dir():
        files.append(("outage.csv", True))
    elif original and log_paths.replay_root(root) == log_paths.DEMO:
        # The field capture has no bundled 15-feature history. Preserve its recorded
        # panels without synthesizing either tree's decisions from partial data.
        panels.append(json.loads((results / "outage.json").read_text(encoding="utf-8")))
    for filename, held in files:
        for name, rows in cases(filename).items():
            r = rows[0]
            lo, hi = floor(seconds(r["window_start"])), ceil(seconds(r["window_end"]))
            level = level_of(rows)
            split = "holdout" if held else "cv" if level == "high" else level
            if filename in ("outage.csv", "ap_1221.csv"):
                split = "field"
            # The AP test ships only numeric observations, never the raw phone log.
            if filename == "ap_1221.csv":
                cache = results / r["path"]
            else:
                cache = cache_name(device_path(root, r["path"]), root)
            with np.load(cache) as f:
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
                slow_events = {}
                if "slow_events" in f:
                    for t, stamps in zip(ts, f["slow_events"], strict=True):
                        if lo <= t < hi and int(t) in lag:
                            slow_events[int(t)-lo] = {key: int(ms) for key, ms in zip(SLOW_EVENTS, stamps, strict=True)
                                                      if ms >= 0}
                if "rules" in f:
                    rules = {int(t): int(v) for t, v in zip(ts, f["rules"]) if lo <= t < hi and v >= 0}
                rule_hits = {}
                if "rule_hits" in f:
                    rule_hits = {int(t) - lo: flags.tolist() for t, flags in zip(ts, f["rule_hits"])
                                 if lo <= t < hi and flags.any()}
            # Twelve prior valid deltas are already included in the feature cache.
            length = max(model.config["window"], *(m.window for m in dashboard_models().values()))
            keep = (ts >= lo - length) & (ts < hi)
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
            chosen = run["folds"][group]["chosen"]
            cfg = run["configs"][chosen["trial"]]
            configs = [[*chosen["thresholds"], cfg["window"]]]
            archived = [[scores[name].get(t) for t in timeline]]
            outage_seconds = []
            field_trial = [None] * (hi-lo)
            fixed, strategy, trees = strategy_replay(model, raw, lo, hi, resets, preheated=split == "field",
                                                    outage_seconds=outage_seconds, reports=reports, field_trial=field_trial)
            for method, stored in tree_scores.items():
                trees[method]["cv"] = [stored.get((name, t)) for t in timeline]
            panels.append(dict(trees=trees, outage_seconds=outage_seconds, field_trial=field_trial,
                               fast=[fast.get(t) for t in timeline],
                               qoe=[qoe.get(t) for t in timeline], report=[reports.get(t) for t in timeline],
                               lag=[lag.get(t) for t in timeline],
                               rules=[rules.get(t) for t in timeline], rule_hits=rule_hits,
                               polls=[polls.get(t) for t in timeline],
                               name=name, title=TITLES.get(name, name), start=wall(lo), split=split,
                               truth=truth.astype(int).tolist(), events=sorted(events),
                               info=info, states=states, config=configs,
                               saved=[[*model.thresholds, model.config["window"]]],
                               cv=archived, strategy=strategy,
                               live=[fixed]))
            if slow_events:
                panels[-1]["slow_events"] = slow_events
    for panel in panels:
        panel["slow"] = slow_flags(panel)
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
