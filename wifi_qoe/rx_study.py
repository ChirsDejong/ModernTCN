"""Replay receive-side evidence without changing the deployed QoE model."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .data import cases, device_path, intervals
from .fast_rx import FastRx
from .model import HERE
from .stream import STAMP, buckets, file_streams, primary, seconds, wall


OUT = HERE / "results"
FOCUS = re.compile(rb"OnForegroundApplicationChanged bundleName: (\S+), uid: (\d+), state: (\d+), isFocused: (\d+)")
STATS = re.compile(rb"([^, ]+)/(\d+)/(\d+)/(\d+)/(\d+)")
TCP = re.compile(rb"UID:(\d+) ChId:2 Tcp:\d+,(\d+),(\d+),")
APPS = (b"com.ss.hm.ugc.aweme.lite", b"com.ss.hm.ugc.aweme", b"com.taobao.taobao4hmos")


def observations(streams, app):
    """Use the main parser for interface binding and join extra records by emission second."""
    extra = defaultdict(list)

    def tap(lines, year):
        for line in lines:
            if (b"WifiNetStats: total/" in line or b"OnForegroundApplicationChanged bundleName:" in line
                    or b"DumpData# DNS:" in line or b"IsWifi2Active" in line):
                if STAMP.match(line):
                    ts = seconds(f"{year}-{line[:18].decode('ascii')}")
                    if last_sec is None or int(ts) > last_sec:
                        extra[int(ts)].append((ts, line))
            yield line

    focus = previous = last_sec = last_stats = last_tcp = None
    uid = None
    for t, b in primary(buckets(((tap(lines, year), year) for lines, year in streams), "hilog")):
        if last_sec is None or t != last_sec + 1:
            previous = last_stats = last_tcp = uid = focus = None
        last_sec = t
        row = dict(second=wall(t), down=int(b["down"]), scan=b.get("scan", 0))
        if b["polls"]:
            link, ts, _, counts = b["polls"][-1]
            row["poll_ms"] = round((ts - t) * 1000)
            if previous is None or previous[0] != link:
                row["new_link"] = 1
            if previous and previous[0] == link:
                dt = ts - previous[1]
                delta = [x - y for x, y in zip(counts, previous[2])]
                if 0.2 <= dt <= 4 and min(delta) >= 0:
                    rx, tx, packets, sent, _ = delta
                    row.update(dt=round(dt, 3), rx_delta=rx, tx_delta=tx, packets_delta=packets,
                               tx_packets_delta=sent, rx_Bps=round(rx / dt), rx_pps=round(packets / dt, 2))
            previous = link, ts, counts
        events = extra.pop(t, [])
        dual = any(b"IsWifi2Active" in v for _, v in events)
        for ts, line in events:
            if m := FOCUS.search(line):
                if m[1] == app:
                    uid = m[2]
                    focus = int(m[3] == b"2" and m[4] == b"1")
                elif m[4] == b"1":
                    focus = 0
            elif b"WifiNetStats: total/" in line:
                values = {k: tuple(map(int, v)) for k, *v in STATS.findall(line.split(b"WifiNetStats: ")[1])}
                if b"total" not in values:
                    continue
                total = values[b"total"]
                row.update(stats_ms=round((ts - t) * 1000), total_rx=total[0], total_tx=total[1],
                           total_packets=total[2], listed=int(app in values))
                if last_stats:
                    row["stats_dt"] = round(ts - last_stats, 3)
                last_stats = ts
                if app in values:
                    rx, tx, n, sent = values[app]
                    row.update(app_rx=rx, app_tx=tx, app_packets=n, app_tx_packets=sent)
                    if total[0] > 0:
                        row["share"] = round(rx / total[0], 5)
            elif uid and focus and not dual and b"WifiId:0,2," in line:
                matching = [(int(n), int(q)) for k, n, q in TCP.findall(line) if uid == k]
                if len(matching) == 1:
                    # Opaque vendor positions, retained only for correlation checks.
                    row.update(tcp_ms=round((ts - t) * 1000), tcp2=matching[0][0], tcp3=matching[0][1])
                    if last_tcp:
                        row["tcp_dt"] = round(ts - last_tcp, 3)
                    last_tcp = ts
        row["focus"] = focus
        yield t, row


def app_for(session):
    if session.startswith("xt2_"):
        return APPS[0]
    return APPS[2] if session.startswith("taobao_") else APPS[1]


def load(root, labels):
    devices = {}
    for name, rows in labels.items():
        if not (intervals(rows, "high") or name.startswith("xt2_")):
            continue
        path = device_path(root, rows[0]["path"])
        if path not in devices:
            devices[path] = dict(signals(observations(file_streams(path / "hilog", "hilog.*.txt"), app_for(name))))
            print(name, len(devices[path]), flush=True)
    return devices


def signals(rows):
    """Experimental flags at the second boundary. Never read labels or future buckets."""
    fast = FastRx()
    with_stats = FastRx()
    stats_time = last_t = share = app_rate = None
    for t, r in rows:
        if last_t is None or t != last_t + 1 or r["down"] or r["focus"] != 1:
            stats_time = share = app_rate = None
        last_t = t
        if r.get("listed") is not None:
            dt = r.get("stats_dt", 0)
            stats_time = t + r["stats_ms"] / 1000
            share = r.get("share")
            app_rate = round(r["app_rx"] / dt) if r["listed"] and 4 <= dt <= 6 else None
        focused = r["focus"] == 1 and not r["down"]
        if focused and stats_time is not None and t + 1 - stats_time <= 6 and app_rate is not None:
            r["recent_app_Bps"] = app_rate
            r["recent_share"] = share
            r["app_slow"] = int(0 < app_rate <= 156250)
        # Both fast paths use only fresh SignalPoll counter deltas, never slow-bucket values.
        dt = r.get("dt", 0)
        fresh = not r["down"] and 0.75 <= dt <= 1.5
        if r.get("packets_delta", 0) > 0:
            r["mean_rx_B"] = round(r["rx_delta"] / r["packets_delta"], 2)
        sample = (t, r["rx_delta"] / dt if fresh else None, r["packets_delta"] / dt if fresh else None,
                  fresh, r["focus"] if not r["down"] else None)
        # The original five-second comparison consumes every hilog second.
        combo, _ = with_stats.update(*sample)
        if combo is not None:
            r["low_packets"] = int(r["rx_pps"] <= 120)
            if r.get("recent_share") is not None:
                r["steady_slow"] = int(r["recent_share"] >= 0.8 and combo)

        # Match the live polling callback: missing poll seconds must interrupt history.
        if r.pop("new_link", False) or r["down"]:
            fast = FastRx()
        if "poll_ms" in r:
            fast_slow, fast_link = fast.update(*sample)
            if fast_link is not None:
                r["fast_link"] = fast_link
            if fast_slow is not None:
                r["fast_slow"] = fast_slow
        yield t, r


def compare_tcp(rows):
    """Diagnostic only: compare the vendor TCP positions with same-interval app counters."""
    values = []
    last = None
    packets = byte_count = count = 0
    for t, r in rows.items():
        if "stats_ms" in r:
            if "tcp_ms" in r and r["tcp_ms"] <= r["stats_ms"]:
                packets += r["tcp2"]
                byte_count += r["tcp3"]
                count += 1
            if last and 4 <= r.get("stats_dt", 0) <= 6 and "app_rx" in r:
                if count in (4, 5, 6):
                    values.append((r["app_rx"], byte_count, r["app_packets"], packets))
            last = t
            packets = byte_count = count = 0
        if "tcp_ms" in r and r["tcp_ms"] > r.get("stats_ms", -1):
            packets += r["tcp2"]
            byte_count += r["tcp3"]
            count += 1
    if not values:
        return {}
    arr = np.asarray(values)
    return dict(periods=len(values),
                corr_tcp3_app_rx=round(float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]), 4),
                corr_tcp2_app_packets=round(float(np.corrcoef(arr[:, 2], arr[:, 3])[0, 1]), 4),
                tcp3_sum_over_app_rx=round(float(arr[:, 1].sum() / arr[:, 0].sum()), 4))


def dump_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


RULES = ("baseline", "low_packets", "app_slow", "steady_slow", "fast_slow", "fast_link")
COMBINED = {"baseline_or_steady": "steady_slow", "baseline_or_fast_slow": "fast_slow",
            "baseline_or_fast_link": "fast_link"}


def summary(rows):
    out = {}
    for key in RULES + tuple(COMBINED):
        if not any(key in r for r in rows):
            continue
        pred = np.array([int(r.get(key, 0)) for r in rows], dtype=bool)
        data = dict(available=sum(key in r for r in rows), flags=int(pred.sum()), n=len(rows))
        if all(r.get("target", "") != "" for r in rows):
            y = np.array([int(r["target"]) for r in rows], dtype=bool)
            tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
            data.update(tp=tp, fp=fp, positives=int(y.sum()), negatives=int((~y).sum()))
        out[key] = data
    return out


def event_summary(name, a, b, rows, base):
    nearby = [(t, r) for t, r in rows.items() if a - 16 < t < b + 15]
    during = [dict(r, baseline=int(base[name, r["second"]]["bad"]))
              for t, r in nearby if a < t + 1 <= b]
    out = dict(session=name, start=f"{wall(a)}.{round((a % 1)*1000):03d}", duration=round(b - a, 3),
               complete_decisions=len(during))
    for key in RULES:
        hits = [r for r in during if r.get(key)]
        out[key + "_flags"] = len(hits)
        if key in ("fast_slow", "fast_link") and hits:
            first = hits[0]
            out[key + "_poll"] = first["second"] + f".{first['poll_ms']:03d}"
            out[key + "_decision"] = wall(seconds(first["second"]) + 1)
    for prefix, lo, hi in (("before", a-15, a), ("during", a, b), ("after", b, b+15)):
        aligned = [r for t, r in nearby if "poll_ms" in r and lo <= t + r["poll_ms"]/1000 < hi and "dt" in r]
        out[prefix + "_n"] = len(aligned)
        for field in ("rx_pps", "rx_Bps"):
            if aligned:
                out[prefix + "_" + field] = round(median(r[field] for r in aligned), 2)
        reports = [r for t, r in nearby if "stats_ms" in r and lo <= t + r["stats_ms"]/1000 < hi]
        out[prefix + "_stats"] = len(reports)
    return out


def run(root):
    labels = {**cases(), **cases("holdout.csv")}
    devices = load(root, labels)
    base = {}
    for filename in ("hilog.csv", "dec_hilog.csv"):
        with (OUT / filename).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                base[r["session"], r["second"]] = r
    groups = defaultdict(list)
    events = []
    for name, rows in labels.items():
        xt2 = name.startswith("xt2_")
        if not (intervals(rows, "high") or xt2):
            continue
        info = rows[0]
        device = devices[device_path(root, info["path"])]
        for t, r in device.items():
            old = base.get((name, r["second"]))
            if old is None:
                continue
            group = "xt2" if xt2 else ("dec" if old["level"] == "holdout" else "nov")
            baseline = int(old["bad"])
            combined = {key: max(baseline, r.get(flag, 0)) for key, flag in COMBINED.items()}
            groups[group].append(dict(session=name, **r, target=old["target"], baseline=baseline, **combined))
        if xt2:
            for a, b in intervals(rows, "probe"):
                events.append(event_summary(name, a, b, device, base))

    dump_csv("rx_seconds.csv", groups["xt2"] + groups["nov"] + groups["dec"])
    dump_csv("rx_events.csv", events)
    xt = devices[device_path(root, labels["xt2_w1"][0]["path"])]
    result = {k: summary(v) for k, v in groups.items()}
    result["xt2_device"] = dict(total_seconds=len(xt), tcp_check=compare_tcp(xt))
    for key in ("dt", "stats_dt", "tcp_dt"):
        v = [r[key] for r in xt.values() if key in r]
        result["xt2_device"][key] = dict(n=len(v), median=median(v), p95=round(float(np.percentile(v, 95)), 3))
    result["xt2_device"]["all_link"] = summary(list(xt.values()))["fast_link"]
    result["xt2_device"]["focused"] = summary([v for v in xt.values() if v["focus"] == 1])
    (OUT / "rx_study.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    run(parser.parse_args().root)
