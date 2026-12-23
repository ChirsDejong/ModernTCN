"""Compare sanitized files with original captures without printing identifiers or raw lines."""
import argparse
from collections import defaultdict
from itertools import tee
import json
from math import ceil, floor
from pathlib import Path
import re

from . import hdc, label_signals, prelabel
from .data import cases
from .fast import ImmediateRx
from .half_second import overlap, stamp
from .stream import FUSED, HILOG, buckets, file_streams, observed_features, recordings, seconds


DEMO = Path(__file__).resolve().parent / "demo_logs"
# Reject unknown text instead of trying to enumerate every possible identifier.
# New producer fields require explicit review before extending this allowlist.
PREFIX = re.compile(rb"\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} ")
ALLOWED = {
    "hilog": re.compile(
        rb"tick|OnForegroundApplicationChanged bundleName: App\d+, isFocused: 0|"
        rb"OnConnectChangedCallBack status:[12], code=0, bssid=AP\d+, instId=[01]|"
        rb"AfterApLinkedprocess, Receive bssid=AP\d+ m_instId = [01]|"
        rb"StaStateMachine: SignalPoll,bssid:AP\d+,networkId:\d+,freq:\d+,wifiLinkType:\d+,"
        rb"rssi:-\d+,chload:\d+,snr:-?\d+,ulDelay:\d+,txLinkSpeed:\d+,rxLinkSpeed:\d+,"
        rb"rxBytes:\d+,txBytes:\d+,rxPackets:\d+,txPackets:\d+,txFailed:\d+(?:,ifName=wlan0)?|"
        rb"AIWifiInfo:txRate:\d+,rxBytes:\d+,txBytes:\d+,rxPackets:\d+,txPackets:\d+,"
        rb"txPpduRetryCnt:\d+,ppduPer:\d+(?:\.\d+)?|"
        rb"networkQoeChanged:level=[45],channel=2|"
        rb"WifiProService: WIFIPRO_QOE_SLOW received|WifiNetworkMgrExt: detect qoe slow, notify dps|"
        rb"WifiProStateMachine: (?:WifiHasNetState-msgCode=13 is received\.|wifi to wifi, app qoe slow)|"
        rb"AdaBoostPredict# Ada(?:_app)?,index:2,rssi:-\d+,chload:\d+,uldelay:\d+,rtt:\d+|"
        rb"AdaBoostPredict# Ada,index:2,NisPsSlow:[01],(?:NProba:(?:\d{1,3}|1000),)?"
        rb"rssi:-\d+(?:,chload:\d+,uldelay:\d+,rtt:\d+)?|"
        rb"wlan0: (?:Event SCAN_STARTED|State: changed|CTRL-EVENT-(?:DIS)?CONNECTED)|"
        rb"AVCODEC_JANK_FAULT LAST_FLUSH_TIME:\d+#DURATION:\d+|"
        rb"\d+ 0 I X/App\d+/(?:TBPlayer: \[log_\d+\] kCore(?:Paused|Release|Error|BufferingStarted|"
        rb"BufferingEnded)|Player: \[s-\d+\] (?:enterbuffering : [01]|send buffering start event|"
        rb"processBufferingEnded))"
    ),
    "kmsg": re.compile(
        rb"<1> \[MPXX\]\[vap:\d+\](?:wal_cfg80211_get_station::(?:rssi\[-\d+\] chload\[\d+\] "
        rb"noise\[-\d+\] snr\[-?\d+\]|cost_time\[\d+\])|hmac_roam_main_change_state::\[0\]->\[[14]\]|"
        rb"hmac_scan_print_scan_params::Now Scan|hmac_scan_print_scan_record_info::scan comp duration time:\d+ms)"
    ),
}


def privacy_check(path):
    count = 0
    for folder in (path / "hilog", path / "kmsg"):
        for file in folder.glob("*"):
            with file.open("rb") as f:
                for n, line in enumerate(f, 1):
                    if not PREFIX.match(line) or not ALLOWED[folder.name].fullmatch(line[19:].rstrip(b"\r\n")):
                        if count < 2:
                            print(f"  {folder.name} line {n}: outside approved format, review locally")
                        count += 1
    return count


def features_by_time(raw, fields, native=None):
    result = {}
    for (t, x, down), bucket in observed_features(raw):
        result[t] = (None if x is None else x[:len(fields)], down)
        if native is not None and ("qoe" in bucket or "report" in bucket or "lag" in bucket):
            native[t] = (bucket.get("qoe"), bucket.get("report"), bucket.get("lag"), bucket.get("slow_events"))
    return result


def mock_input(path, session):
    """Apply the same log filter and initial thirty seconds as the mock phone."""
    start = int(seconds(session["start"])) - 6
    end = int(seconds(session["window_end"]))

    def source():
        for lines, year in file_streams(path / "hilog", "hilog.*.txt"):
            for line in lines:
                if hdc.relevant(line):
                    t = seconds(f"{year}-{line[:18].decode('ascii')}")
                    if t >= end:
                        return
                    if t >= start - 30:
                        yield line
    return features_by_time(buckets([(source(), int(session["start"][:4]))], "hilog"), HILOG)


def extract(device, sessions):
    quick = defaultdict(list)

    def receive(at, ts, bps, pps, status):
        t = seconds(f"{sessions[0]['window_start'][:4]}-{at}")
        quick[int(t)].append((t, ts, bps, pps, status))
    native = {}
    normal = features_by_time(recordings(device, on_signal=ImmediateRx(receive)), HILOG, native)
    kernel = device / "kmsg" if any((device / "kmsg").glob("hilog_kmsg.*")) else None
    fused = features_by_time(recordings(device, kernel), FUSED)
    halves = buckets(file_streams(device / "hilog", "hilog.*.txt"), "hilog", half=True)
    even, odd = tee(overlap(halves))
    half = features_by_time(((t, b) for t, b in even if t % 1 == 0), HILOG)
    half.update(features_by_time(((t, b) for t, b in odd if t % 1 != 0), HILOG))
    result = dict(hilog=normal, fused=fused, half=half, quick=quick, qoe=native,
                  context=label_signals.extract(device), player=prelabel.extract(device))
    for r in sessions:
        if r["session"] == "ecnu_roam_pm_video":
            result["mock"] = mock_input(device, r)
    return result


def compare(r, ref, sample):
    name = r["session"]
    start, end = map(seconds, (r["window_start"], r["window_end"]))
    lo, hi = floor(start), ceil(end)
    wrong = {}
    for mode in ("hilog", "fused", "half", "quick", "qoe", "context", "mock"):
        if mode == "mock" and name != "ecnu_roam_pm_video":
            continue
        a, b = ref[mode], sample[mode]
        before = {"hilog": 75, "fused": 15, "half": 15}.get(mode, 0)
        diff = [t for t in sorted(a.keys() | b.keys())
                if lo-before <= t < hi and a.get(t) != b.get(t)]
        if diff:
            t = diff[0]
            cols = ""
            if (mode in ("hilog", "fused", "half", "mock") and t in a and t in b
                    and a[t][0] and b[t][0]):
                cols = ",".join(k for k, x, y in zip(FUSED, a[t][0], b[t][0]) if x != y)
            wrong[mode] = f"{len(diff)} mismatches, first {stamp(t)} {cols}"

    def intervals(batch):
        return sorted((round(max(start, e["start"])*1000), round(min(end, e["end"])*1000), e["kind"])
                      for e in batch["player"] if e["end"] > start and e["start"] < end)

    events = intervals(ref)
    if events != intervals(sample):
        wrong["player"] = f"{len(events)} vs {len(intervals(sample))} intervals or boundaries differ"
    obs = [v for t, v in ref["context"].items() if lo <= t < hi]
    good = sum(v[0] is not None and not v[1] for t, v in ref["hilog"].items() if lo <= t < hi)
    half = sum(lo <= t < hi for t in ref["half"])
    print(f'{name:19} sec={len(obs):4} inputs={good:4} k_match={sum(v["k"] for v in obs):4} '
          f'half={half:4} player={len(events):3}  {wrong or "OK"}', flush=True)
    return not wrong


def check(root, demo):
    index = json.loads((demo / "index.json").read_text(encoding="utf-8-sig"))["devices"]
    groups = defaultdict(list)
    for rows in {**cases(), **cases("holdout.csv")}.values():
        groups[rows[0]["path"]].append(next(r for r in rows if r["confidence"] != "ignore"))
    passed = flagged = total = 0
    for pattern, sessions in groups.items():
        matches = list(root.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"{sessions[0]['session']} 需要一份本地原始采集，请用 --root 指定完整日志目录")
        original = matches[0]
        sliced = (demo / index[pattern]).resolve()
        if sliced.parent != demo.resolve() or original.resolve() == sliced:
            raise ValueError("演示目录越界或与原始采集目录相同")
        flagged += privacy_check(sliced)
        ref, sample = extract(original, sessions), extract(sliced, sessions)
        for r in sessions:
            total += 1
            passed += compare(r, ref, sample)
    print(f"{passed}/{total} windows equivalent; {flagged} lines outside approved formats")
    return passed == total and not flagged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--demo", type=Path, default=DEMO)
    args = parser.parse_args()
    raise SystemExit(0 if check(args.root, args.demo) else 1)
