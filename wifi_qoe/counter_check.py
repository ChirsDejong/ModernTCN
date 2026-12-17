"""Compare wlan0 driver counters with 5-second system accounting. No log content is saved."""
import argparse
import json
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from .data import cases, device_path
from .stream import COUNTERS, NUMBERS, STAMP, buckets, file_streams, primary, seconds

TOTAL = re.compile(rb"WifiNetStats: total/(\d+)/(\d+)/(\d+)/(\d+)(?:,|\s|$)")
FIELDS = [k.decode() for k in COUNTERS[:4]]


def collect(device):
    reports, polls, stops = [], [], []
    seq = 0

    def lines(f, year):
        nonlocal seq
        for line in f:
            seq += 1
            if b"WifiNetStats:" in line and STAMP.match(line):
                t = round(seconds(f"{year}-{line[:18].decode()}") * 1000)
                if match := TOTAL.search(line):
                    reports.append((t, seq, np.array(match.groups(), dtype=np.int64)))
                elif b"get base network stats" in line or b"StopNetStats" in line:
                    stops.append(t)
            yield line

    streams = ((lines(f, year), year) for f, year in file_streams(device / "hilog", "hilog.*.txt"))

    def arrival(sec, line, bucket):
        ms = sec * 1000 + int(line[15:18])
        if b"AIWifiInfo:" in line:
            d = dict(NUMBERS.findall(line))
            if all(d.get(k, b"").isdigit() for k in COUNTERS[:4]):
                sign = tuple(int(d[k]) for k in COUNTERS[:4])
                bucket.setdefault("ai_time", {})[sign] = (ms, seq)
        elif b"SignalPoll,bssid:" in line:
            link, ts, _, counts, main = bucket["polls"][-1]
            bucket.setdefault("seen", {})[(link, ts, counts)] = main, seq
        else:
            stops.append(ms)

    previous = prior = None
    changed = 0
    for sec, b in primary(buckets(streams, "hilog", arrival)):
        if previous != sec - 1:
            prior = bound = None
        if b.get("connected") is False:
            bound = None
        previous = sec
        different = False
        for link, ts, _, counts in b["polls"]:
            t = round(ts * 1000)
            main, order = b["seen"][link, ts, counts]
            different = (prior is not None and prior[0][:2] == link[:2] and prior[0][2:] != link[2:]
                         and 0.2 <= ts - prior[1] <= 4 and all(n >= p for n, p in zip(counts, prior[2])))
            prior = link, ts, counts
            ready = t
            if not main and link[:2] != bound and counts[:4] in b["ai"]:
                # For a fresh binding the poll becomes attributable only when AIWifiInfo arrives.
                at, pos = b["ai_time"][counts[:4]]
                ready, order = max(t, at), max(order, pos)
            polls.append((t, ready, order, link[:2], np.array(counts[:4], dtype=np.int64), link[2:]))
            bound = link[:2]
        changed += int(different)
    polls.sort(key=lambda p: p[0])
    return reports, polls, sorted(stops), changed


def align(device):
    reports, polls, stops, changed = collect(device)
    times = [p[0] for p in polls]
    breaks = np.zeros(len(polls), dtype=int)
    switches = breaks.copy()
    for j, (prev, cur) in enumerate(zip(polls, polls[1:]), 1):
        invalid = (prev[3] != cur[3] or not 200 <= cur[0] - prev[0] <= 2000
                   or np.any(cur[4] < prev[4]))
        breaks[j] = breaks[j-1] + invalid
        switches[j] = switches[j-1] + int(prev[5] != cur[5])

    def past(report):
        t, order, _ = report
        i = bisect_right(times, t) - 1
        while i >= 0 and (polls[i][1] > t or polls[i][2] > order):
            i -= 1
        return i

    def interp(i, t):
        a, b = polls[i], polls[i+1]
        return a[4] + (b[4] - a[4]) * ((t - a[0]) / (b[0] - a[0]))

    kept, unstable, skipped = [], [], Counter()
    for a, b in zip(reports, reports[1:]):
        t0, t1 = a[0], b[0]
        if not 4000 <= t1 - t0 <= 6000:
            skipped["irregular_report_interval"] += 1
            continue
        i, j = past(a), past(b)
        if i < 0 or j <= i or max(t0 - times[i], t1 - times[j]) > 1500:
            skipped["missing_or_stale_poll"] += 1
            continue
        if breaks[j] != breaks[i] or bisect_right(stops, times[i]) != bisect_right(stops, t1):
            skipped["link_reset_or_gap"] += 1
            continue
        if switches[j] != switches[i]:
            skipped["frequency_or_link_type_change"] += 1
            unstable.append((b[2], polls[j][4] - polls[i][4]))
            continue
        offline = None
        if (j+1 < len(times) and breaks[j+1] == breaks[i] and switches[j+1] == switches[i] and
                times[i+1] > t0 and times[j+1] > t1 and
                bisect_right(stops, times[j+1]) == bisect_right(stops, t1)):
            offline = interp(j, t1) - interp(i, t0)
        kept.append((b[2], polls[j][4] - polls[i][4], offline, t1-t0, t0-times[i], t1-times[j]))
    return dict(reports=len(reports), polls=len(polls), delta_changed_seconds=changed, skipped=dict(skipped)), kept, unstable


def compare(rows, index):
    ref = np.stack([r[0] for r in rows])
    estimate = np.stack([r[index] for r in rows])
    result = {}
    for k, u, v in zip(FIELDS, ref.T, estimate.T):
        errors = np.abs(v - u)
        nz = u > 0
        result[k] = dict(net_total=int(u.sum()), signal_total=round(float(v.sum()), 2),
                         net_nonzero=int(nz.sum()), signal_only=int(((v > 0) & ~nz).sum()),
                         bias=float((v - u).sum() / u.sum()), wape=float(errors.sum() / u.sum()),
                         mae=float(errors.mean()), median_abs=float(np.median(errors)),
                         p95_abs=float(np.percentile(errors, 95)),
                         within_10_pct=float((errors[nz] <= 0.1*u[nz]).mean()),
                         pearson=float(np.corrcoef(u, v)[0, 1]))
    return result


def summarize(rows):
    same = [r for r in rows if r[2] is not None]
    dt, lag0, lag1 = np.array([r[3:] for r in rows]).T
    def quantiles(x):
        return {f"p{p}": float(np.percentile(x, p)) for p in (5, 50, 95)}
    return dict(periods=len(rows), report_ms=quantiles(dt), poll_span_ms=quantiles(dt+lag0-lag1),
                previous_poll_age_ms=quantiles(lag0), latest_poll_age_ms=quantiles(lag1),
                online=compare(rows, 1), matched_periods=len(same),
                online_matched=compare(same, 1), interpolated=compare(same, 2))


def run(root):
    groups = {device_path(root, rows[0]["path"]): re.sub(r"_w\d+$", "", name)
              for name, rows in cases().items()}
    result, all_rows, switched = {}, [], []
    compact = []
    for device, name in groups.items():
        details, rows, unstable = align(device)
        switched.extend(unstable)
        result[name] = {**details, **summarize(rows)}
        all_rows.extend(rows)
        if name != "xt2":
            compact.extend(rows)
        print(name, details, len(rows), flush=True)
    report = dict(all=summarize(all_rows), devices=result,
                  without_xt2=summarize(compact),
                  including_unstable=dict(periods=len(all_rows)+len(switched),
                                          online=compare(all_rows+switched, 1)))
    path = Path(__file__).parent / "results" / "counters.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["all"]["online"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    run(parser.parse_args().root)
