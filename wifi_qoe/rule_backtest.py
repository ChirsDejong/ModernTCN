"""Replay independent, causal packet rules on original captures beside the hilog model."""
import csv
import json
from collections import defaultdict
from math import ceil, floor
from statistics import median

import numpy as np
import torch

from .adaptive import History
from .data import cases, device_path, intervals, level_of, targets
from .log_paths import ORIGINAL
from .model import HERE, window_rows
from .panel import read_scores
from .predict import Predictor, timed_score
from .rules import RULES, packet_rules
from .stream import buckets, file_streams, observed_features, seconds, wall


OUT = HERE / "work" / "rule_backtest"
METHODS = RULES + ("low_rate", "fixed", "model", "qoe_slow")


def replay(path):
    """Read each capture once, including unsupported formats in the coverage inventory."""
    samples, records = [], {}

    def primary_rows():
        for row, bucket in observed_features(buckets(file_streams(path, "*"), "hilog")):
            t = row[0]
            samples.append(row)
            level = bucket.get("report")
            records[t] = dict(qoe_slow=int(level[1] == 5) if level else None,
                              qoe_ms=level[0] if level else None,
                              lag_mask=bucket["lag"][1] if "lag" in bucket else None,
                              disconnected=bucket.get("main_disconnect", False),
                              polls=len(bucket["polls"]))
            yield t, bucket

    for t, flags in packet_rules(primary_rows()):
        records[t].update(flags)
    return samples, records


def model_flags(samples, records, model, start, end, archived=None, fold=None):
    """The fold's weights never trained on the scored site. Keep the fold's own cutoffs."""
    base = np.array(fold["thresholds"]) if fold else model.thresholds
    length = fold["window"] if fold else model.config["window"]
    history = History()
    for t, x, down in window_rows(samples, length):
        if t < start:
            continue
        if t >= end:
            break
        if records[t]["disconnected"]:
            history.reset(t)
        cuts = history.cuts(base, t, x, down)
        if x is None or down or (archived is not None and t not in archived):
            history.hold_left = 0
            continue
        if archived is None:
            scores, elapsed = timed_score(model, x)
        else:
            scores, elapsed = np.array(archived[t][::2]), None
        state, _, held = history.decide(x, scores, cuts)
        yield t, dict(fixed=int(scores[0] >= base[0]), model=None if state == "warming" else int(state == "bad"),
                      infer_ms=elapsed, score=float(scores[0]), threshold=float(cuts[0]), held=int(held))


def select_rate(rows):
    """Select once on November. A zero cut disables alarms if no other cut is feasible."""
    pairs = [(r["rx_Bps"], r["target"]) for r in rows
             if r["target"] >= 0 and r.get("rx_Bps") is not None]
    pos = sum(label for _, label in pairs)
    neg = len(pairs) - pos
    if not pos or not neg:
        raise ValueError("11 月缺少有效的正样本或负样本")
    grid = []
    for cut in (0, 1, *(2**i for i in range(7, 21))):
        hits = [y for rate, y in pairs if rate < cut]
        tp = sum(hits)
        fp = len(hits) - tp
        grid.append(dict(cut_Bps=cut, positive=pos, negative=neg, tp=tp, fp=fp,
                         fpr=fp/neg, f1=2*tp/(pos+len(hits))))
    best = max((r for r in grid if r["fpr"] <= 0.10), key=lambda r: r["f1"])
    for r in grid:
        r["selected"] = int(r is best)
    return best["cut_Bps"], grid


def summarize(series, events, method, required=()):
    """Return coverage, second-level counts and delay at second end. Missing stays unknown."""
    eligible = {k: r for k, r in series.items() if r["target"] >= 0
                and all(r.get(m) is not None for m in required)}
    valid = {k: r for k, r in eligible.items() if r.get(method) is not None}
    alarms = {k for k, r in valid.items() if r[method]}
    positive = sum(r["target"] for r in eligible.values())
    hit = sum(valid[k]["target"] for k in alarms)
    delays, by_end, runs, hits, preactive = [], 0, 0, 0, 0
    for session, a, b in events:
        active = [t for t in range(floor(a), ceil(b)) if (session, t) in alarms]
        if active:
            hits += 1
            prior = series.get((session, active[0]-1), {}).get(method)
            if prior == 0:
                delays.append(active[0]+1-a)
            elif prior == 1:
                preactive += 1
            by_end += active[0]+1 <= b
            runs += 1 + sum(y > x+1 for x, y in zip(active, active[1:]))
    return dict(method=method, positive=positive, negative=len(eligible)-positive,
                covered_positive=sum(r["target"] for r in valid.values()),
                covered_negative=sum(1-r["target"] for r in valid.values()),
                tp=hit, fp=len(alarms)-hit, events=len(events), hits=hits, by_end=by_end,
                runs=runs, prior_alarm=preactive, confirmed_starts=len(delays),
                median_delay=round(median(delays), 3) if delays else None)


def compare_qoe(series, events, strategy):
    """Match on device/session, valid truth and both decisions. No packet-rule eligibility gate."""
    methods = (strategy, "qoe_slow")
    truth = {k: r for k, r in series.items() if r["target"] in (0, 1)}
    paired = {k: r for k, r in truth.items() if all(r.get(m) is not None for m in methods)}
    results = []
    for name, a, b in events:
        times = [t for t in range(floor(a), ceil(b)) if (name, t) in paired]
        event = dict(session=name, start=f"{wall(a)}.{round(a*1000)%1000:03d}",
                     duration_s=round(b-a, 3), common=len(times))
        for key, method in zip(("strategy", "native"), methods):
            t = next((t for t in times if paired[name, t][method]), None)
            status = "miss" if times else "unavailable"
            if t is not None:
                prior = truth.get((name, t-1), {}).get(method)
                status = "new" if prior == 0 else "prior" if prior == 1 else "unknown_start"
            event[key+"_status"] = status
            event[key+"_first_end"] = wall(t+1) if t is not None else None
            event[key+"_delay_s"] = round(t+1-a, 3) if status == "new" else None
        results.append(event)

    def ratio(n, d):
        return n/d if d else None

    totals = []
    for method in methods:
        stats = summarize(series, events, method, methods)
        tp, fp = stats["tp"], stats["fp"]
        fn, tn = stats["positive"] - tp, stats["negative"] - fp
        totals.append(dict(method=method, labelled=len(truth),
                           available=sum(r.get(method) is not None for r in truth.values()),
                           common=len(paired), tp=tp, fp=fp, fn=fn, tn=tn,
                           recall=ratio(tp, tp+fn), precision=ratio(tp, tp+fp), fpr=ratio(fp, fp+tn),
                           f1=ratio(2*tp, 2*tp+fp+fn), events=len(events),
                           covered_events=sum(e["common"] > 0 for e in results),
                           hits=stats["hits"], by_end=stats["by_end"]))
    return totals, results


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    model = Predictor()
    saved = read_scores(HERE / "results", "hilog")
    cv = json.loads((HERE / "results/hilog.json").read_text(encoding="utf-8"))
    catalog = defaultdict(list)
    for split, labels in (("nov", cases()), ("dec01", cases("holdout.csv")), ("dec17", cases("outage.csv"))):
        for name, rows in labels.items():
            catalog[device_path(ORIGINAL, rows[0]["path"]) / "hilog"].append((split, name, rows))
    sections, events = defaultdict(dict), defaultdict(list)
    coverage, summary, detail = [], [], []
    for i, path in enumerate(sorted(ORIGINAL.rglob("hilog")), 1):
        if not path.is_dir():
            continue
        samples, records = replay(path)
        names = [name for _, name, _ in catalog[path]]
        device = names[0] if names else f"other_{i:02d}"
        for split, name, rows in catalog[path]:
            if level_of(rows) != "high":
                continue
            lo, hi = floor(seconds(rows[0]["window_start"])), ceil(seconds(rows[0]["window_end"]))
            scores = fold = None
            if split == "nov":
                chosen = cv["folds"][rows[0]["group"]]["chosen"]
                fold = dict(cv["configs"][chosen["trial"]], thresholds=chosen["thresholds"])
                scores = saved[name]
            start, end = (samples[0][0], samples[-1][0]) if split == "dec17" else (lo, hi)
            for t, flags in model_flags(samples, records, model, start, end, scores, fold):
                records[t].update(flags)
            # Recompute the actual deployed strategy on training sites too. Preserve the
            # archived out-of-site results separately so we can see the generalization gap.
            if split == "nov":
                for t, flags in model_flags(samples, records, model, start, end):
                    records[t].update(current=flags["model"], current_ms=flags["infer_ms"],
                                      score=flags["score"], threshold=flags["threshold"], held=flags["held"])
            else:
                for t, row in records.items():
                    if "model" in row:
                        row.update(current=row["model"], current_ms=row["infer_ms"])
            for t, label in zip(range(lo, hi), targets(np.arange(lo, hi), rows)):
                row = records.setdefault(t, {})
                row.update(target=int(label), session=name)
                sections[split][name, t] = row
            for a, b in sorted(intervals(rows, "high")):
                if events[split] and events[split][-1][0] == name and a <= events[split][-1][2]:
                    _, prev, stop = events[split].pop()
                    a, b = prev, max(stop, b)
                events[split].append((name, a, b))
        counts = dict(device=device, files=len(list(path.glob("*"))), observed=len(samples),
                      labelled=sum(r.get("target", -1) >= 0 for r in records.values()),
                      excluded=sum(r.get("target") == -1 for r in records.values()),
                      primary_polls=sum(r.get("polls", 0) for r in records.values()),
                      rule_seconds=sum(r.get("zero") is not None for r in records.values()),
                      native_seconds=sum(r.get("qoe_slow") is not None for r in records.values()))
        counts.update({k: sum(r.get(k) == 1 for r in records.values()) for k in RULES+("qoe_slow",)})
        coverage.append(counts)
        print(device, counts["observed"], counts["rule_seconds"], flush=True)
        for t, r in sorted(records.items()):
            if not r.get("polls") and r.get("qoe_slow") is None and "target" not in r and "model" not in r:
                continue
            detail.append((device, t, r))
    cut, grid = select_rate(sections["nov"].values())
    write("low_rate_grid.csv", grid)
    by_device = {row["device"]: row for row in coverage}
    for row in coverage:
        row["low_rate"] = 0
    fields = ("session", "target", "poll_ms", "rx_packets", "tx_packets", "rx_Bps", *METHODS,
              "lag_mask", "infer_ms", "current", "current_ms", "score", "threshold", "held", "qoe_ms")
    output = []
    for device, t, row in detail:
        if row.get("rx_Bps") is not None:
            row["low_rate"] = int(row["rx_Bps"] < cut)
            by_device[device]["low_rate"] += row["low_rate"]
        output.append(dict(device=device, time=wall(t), **{k: row.get(k) for k in fields}))
    comparison, event_detail = [], []
    for split, rows in sections.items():
        for strategy in (("current", "model") if split == "nov" else ("current",)):
            version = "leave_site_out" if strategy == "model" else "deployed"
            totals, episodes = compare_qoe(rows, events[split], strategy)
            comparison.extend(dict(split=split, weights=version, session="all", **s) for s in totals)
            event_detail.extend(dict(split=split, weights=version, **e) for e in episodes)
            for session in sorted({name for name, _ in rows}):
                part = {k: r for k, r in rows.items() if k[0] == session}
                totals, _ = compare_qoe(part, [e for e in events[split] if e[0] == session], strategy)
                comparison.extend(dict(split=split, weights=version, session=session, **s) for s in totals)
        for scope, required in (("all", ()), ("paired", ("zero", "model")),
                                ("with_native", ("zero", "model", "qoe_slow"))):
            for method in METHODS:
                if scope == "paired" and method == "qoe_slow":
                    continue
                summary.append(dict(split=split, scope=scope, **summarize(rows, events[split], method, required)))
    write("coverage.csv", coverage)
    write("seconds.csv", output)
    write("summary.csv", summary)
    write("strategy_vs_qoe.csv", comparison)
    write("strategy_vs_qoe_events.csv", event_detail)


if __name__ == "__main__":
    run()
