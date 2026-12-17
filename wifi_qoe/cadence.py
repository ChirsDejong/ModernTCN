"""Read-only cadence audit. Counts log arrivals, not model predictions."""
import argparse
import re
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from itertools import pairwise
from pathlib import Path

from .fast import ImmediateRx
from .stream import NUMBERS, STAMP, buckets, file_streams, seconds


TAGS = {
    b"AdaBoostPredict# Ada": "RTT",
    b"AIWifiInfo:txRate:": "AIWifiInfo",
    b"WifiNetStats: total/": "netstats",
    b"IpQosMonitor: IPv6 deltaTcpTxPkts": "tcp6",
    b"wlan0: Event SCAN_STARTED": "scan_start",
    b"wlan0: Event SCAN_RESULTS": "scan_result",
    b"wlan0: State: ": "state",
    b"wlan0: CTRL-EVENT-DISCONNECTED": "down",
    b"wlan0: CTRL-EVENT-CONNECTED": "up",
    b"[DUBAI] tcp_pkt:uid:": "k_tcp",
    b"[vap:0]hmac_tx_amsdu_ampdu_switch::master rx": "k_master_vap0",
    b"artp_network_quality_": "app_quality",
    b"ProcessEventDataFrameReceived, event:20 ifName:wlan0": "hdf_event20",
}
EVENT = re.compile(b"|".join(map(re.escape, TAGS)))


def collect(device):
    times = defaultdict(list)
    recent = deque(maxlen=4)
    rx = ImmediateRx(lambda *_: None)

    def on_signal(t, line, bucket):
        before = rx.latest
        rx(t, line, bucket)
        if not rx.latest or (before and rx.latest[0] != before[0]):
            recent.clear()
        if rx.latest and rx.latest != before:
            at = t * 1000 + int(line[15:18])
            x = bucket["polls"][-1][2]
            recent.append((at, (x[0], x[1], x[3])))
            times["poll"].append(at)

    def observe(lines, year):
        for line in lines:
            if (match := EVENT.search(line)) and STAMP.match(line):
                at = round(seconds(f"{year}-{line[:18].decode()}") * 1000)
                key = TAGS[match[0]]
                if key != "RTT":
                    times[key].append(at)
                    if key == "state" and b"COMPLETED -> " in line:
                        state = line.split(b"COMPLETED -> ", 1)[1].split()[0]
                        if state in (b"GROUP_HANDSHAKE", b"ASSOCIATING", b"ASSOCIATED"):
                            times[state.decode()].append(at)
                elif b",index:2," in line and b",rssi:" in line:
                    values = dict(NUMBERS.findall(line))
                    sig = tuple(float(values.get(k, -999)) for k in (b"rssi", b"chload", b"uldelay"))
                    if (0 < float(values.get(b"rtt", 0)) < 60000
                            and any(0 <= at - t <= 2000 and sig == s for t, s in recent)
                            and (not times[key] or at - times[key][-1] > 20)):
                        times[key].append(at)
            yield line

    streams = file_streams(device / "hilog", "hilog.*.txt")
    for _ in buckets(((observe(lines, year), year) for lines, year in streams), "hilog", on_signal):
        pass
    kernel = device / "kmsg"
    if any(kernel.glob("hilog_kmsg.*")):
        for lines, year in file_streams(kernel, "hilog_kmsg.*"):
            for _ in observe(lines, year):
                pass
    times["poll+RTT"] = times["poll"] + times["RTT"]
    return {k: sorted(v) for k, v in times.items() if v}


def delays(starts, ends, limit):
    for t in starts:
        i = bisect_right(ends, t)
        if i < len(ends) and ends[i] - t <= limit:
            yield ends[i] - t


def quantiles(values):
    v = sorted(values)
    return [v[int(q * len(v))] for q in (0.1, 0.5, 0.9)] if v else []


def audit(root):
    groups, counts, gaps = Counter(), Counter(), defaultdict(list)
    waits = defaultdict(list)
    devices = sorted({p.parent.parent for p in root.rglob("hilog.*.txt") if p.parent.name == "hilog"})
    if not devices:
        raise FileNotFoundError(f"没有找到 hilog/hilog.*.txt 文件，目录为 {root}")
    for device in devices:
        times = collect(device)
        for key, stamps in times.items():
            groups[key] += 1
            counts[key] += len(stamps)
            gaps[key].extend(b - a for a, b in pairwise(stamps))
        for start, end, limit in (("RTT", "poll", 4000), ("scan_start", "scan_result", 10000)):
            waits[f"{start}->{end}"].extend(delays(times.get(start, []), times.get(end, []), limit))
    print("source  recordings  observations  gap_ms_[p10,p50,p90]")
    for key in sorted(counts):
        print(key, groups[key], counts[key], quantiles(gaps[key]))
    for key, values in waits.items():
        print(key, len(values), quantiles(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    audit(parser.parse_args().root)
