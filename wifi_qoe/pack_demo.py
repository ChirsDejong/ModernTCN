"""Build reviewable replay slices. Reconstruct only named fields, never copy log lines."""
import argparse
import csv
import json
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

from . import kmsg, prelabel
from .stream import (CALLBACK, COUNTERS, INTERFACE, LINKED, NUMBERS, SIGNAL, STAMP,
                     file_streams, lag_event, native_qoe, seconds, wall, wifi_qoe_level)

HERE = Path(__file__).resolve().parent


def captures():
    grouped = defaultdict(list)
    for name in ("cases.csv", "holdout.csv"):
        with (HERE / name).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                grouped[r["path"]].append((floor(seconds(r["window_start"])) - 100,
                                            ceil(seconds(r["window_end"])) + 1))
    for i, (pattern, ranges) in enumerate(sorted(grouped.items()), 1):
        spans = []
        for a, b in sorted(set(ranges)):
            if spans and spans[-1][1] >= a:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
        yield pattern, f"capture_{i:02d}", spans


def kernel_message(line):
    d = kmsg.parse_kmsg(line)
    if not d:
        return
    head = f"<1> [MPXX][vap:{d['vap']}]"
    if "signal" in d:
        rssi, load, noise, snr = map(int, kmsg._STATION.search(line).groups())
        return head + f"wal_cfg80211_get_station::rssi[{rssi}] chload[{load}] noise[{noise}] snr[{snr}]"
    if "k_station_cost" in d:
        return head + f"wal_cfg80211_get_station::cost_time[{d['k_station_cost']}]"
    if "k_scan_ms" in d:
        return head + f"hmac_scan_print_scan_record_info::scan comp duration time:{d['k_scan_ms']}ms"
    if "k_scan_start" in d:
        return head + "hmac_scan_print_scan_params::Now Scan"
    if "k_roam" in d:
        return head + f"hmac_roam_main_change_state::[0]->[{int(kmsg._ROAM.search(line)[0][-2:-1])}]"


class Projector:
    def __init__(self):
        self.tables = defaultdict(dict)
        self.links = {}
        self.open_playback = set()

    def alias(self, domain, value):
        table = self.tables[domain]
        return table.setdefault(value, len(table) + 1)

    def ap(self, address):
        return f"AP{self.alias('ap', address)}"

    def hilog(self, line):
        if b"OnConnectChangedCallBack status:" in line:
            if m := CALLBACK.search(line):
                self.links[m[3]] = m[2] if m[1] == b"1" else None
                return (f"OnConnectChangedCallBack status:{int(m[1])}, code=0, "
                        f"bssid={self.ap(m[2])}, instId={int(m[3])}")
        elif b"AfterApLinkedprocess, Receive bssid=" in line:
            if m := LINKED.search(line):
                self.links[m[2]] = m[1]
                return f"AfterApLinkedprocess, Receive bssid={self.ap(m[1])} m_instId = {int(m[2])}"
        elif b"StaStateMachine: SignalPoll,bssid:" in line:
            d = dict(NUMBERS.findall(line))
            if not all(k in d for k in SIGNAL + COUNTERS):
                return
            addr = line.split(b"bssid:", 1)[1].split(b",", 1)[0]
            interface = INTERFACE.search(line)
            if self.links.get(b"1") == addr or (interface and interface[1] != b"wlan0"):
                return
            net = self.alias("net", d.get(b"networkId"))
            values = [f"{k.decode()}:{int(d[k])}" for k in (b"freq", b"wifiLinkType") + SIGNAL + COUNTERS if k in d]
            # A slice can start after the callback. Transfer known primary attribution only.
            iface = ",ifName=wlan0" if interface or self.links.get(b"0") == addr else ""
            return f"StaStateMachine: SignalPoll,bssid:{self.ap(addr)},networkId:{net}," + ",".join(values) + iface
        elif b"AIWifiInfo:txRate:" in line:
            d = dict(NUMBERS.findall(line))
            keys = (b"txRate",) + COUNTERS[:4] + (b"txPpduRetryCnt", b"ppduPer")
            if all(k in d for k in COUNTERS[:4]):
                return "AIWifiInfo:" + ",".join(f"{k.decode()}:{d[k].decode()}" for k in keys if k in d)
        elif lag_event(line):
            if b"WifiHasNetState-msgCode=13" in line:
                return "WifiProStateMachine: WifiHasNetState-msgCode=13 is received."
            if b"wifi to wifi, app qoe slow" in line:
                return "WifiProStateMachine: wifi to wifi, app qoe slow"
            return "WifiProService: WIFIPRO_QOE_SLOW received"
        elif b"networkQoeChanged:" in line:
            level = wifi_qoe_level(line)
            if level is not None:
                return f"networkQoeChanged:level={level},channel=2"
        elif b"AdaBoostPredict# Ada" in line and b",index:2," in line and b",rssi:" in line:
            d = dict(NUMBERS.findall(line))
            kind = "Ada_app" if b"Ada_app," in line else "Ada"
            head = f"AdaBoostPredict# {kind},index:2,"
            decision = native_qoe(line, d)
            if decision is not None:
                slow, score = decision
                head += f"NisPsSlow:{slow},"
                if score is not None:
                    head += f"NProba:{score},"
            keys = (b"rssi", b"chload", b"uldelay", b"rtt")
            rtt = float(d.get(b"rtt", -1))
            if all(k in d for k in keys) and (0 < rtt < 60000 or (decision is not None and rtt == 0)):
                return head + ",".join(f"{k.decode()}:{d[k].decode()}" for k in keys)
            if decision is not None:
                return head + "rssi:" + d[b"rssi"].decode()
        elif b"wlan0:" in line:
            for event in ("Event SCAN_STARTED", "State: ", "CTRL-EVENT-DISCONNECTED", "CTRL-EVENT-CONNECTED"):
                if ("wlan0: " + event).encode() in line:
                    return "wlan0: " + event + ("changed" if event == "State: " else "")
        if b"AVCODEC_JANK_FAULT" in line:
            if m := prelabel._JANK.search(line):
                return f"AVCODEC_JANK_FAULT LAST_FLUSH_TIME:{int(m[1])}#DURATION:{int(m[2])}"
            return
        if b"OnForegroundApplicationChanged" in line:
            if m := prelabel._FOCUS.search(line):
                return f"OnForegroundApplicationChanged bundleName: App{self.alias('app', m[1])}, isFocused: 0"
        if b"buffering" not in line and b"processBufferingEnded" not in line and b"kCore" not in line:
            return
        event = prelabel._event(line)
        fields = line[18:].split(None, 4)
        if not event or len(fields) < 4:
            return
        stream, family, value = event
        key = fields[0], stream, family
        if value == b"BufferingStarted":
            self.open_playback.add(key)
        else:
            self.open_playback.discard(key)
        n = self.alias("player", stream)
        pid = self.alias("pid", fields[0])
        app = self.alias("app", fields[3].partition(b"/")[2].partition(b"/")[0])
        head = f"{pid} 0 I X/App{app}/"
        if family == "core":
            return head + f"TBPlayer: [log_{n}] kCore{value.decode()}"
        text = ("enterbuffering : 1" if value == b"BufferingStarted" else "enterbuffering : 0") if family == "enter" else (
            "send buffering start event" if value == b"BufferingStarted" else "processBufferingEnded")
        return head + f"Player: [s-{n}] " + text


def project(device, output, spans, kernel):
    folder, pattern = ("kmsg", "hilog_kmsg.*") if kernel else ("hilog", "hilog.*.txt")
    files = device / folder
    if not any(files.glob(pattern)):
        return
    dest = output / folder
    dest.mkdir(parents=True, exist_ok=True)
    projector = Projector()
    parts = [[] for _ in spans]
    prefix = previous_half = None
    for f, year in file_streams(files, pattern):
        for line in f:
            if line[:14] != prefix:
                if not STAMP.match(line):
                    continue
                prefix = line[:14]
                t = int(seconds(f"{year}-{prefix.decode('ascii')}"))
                part = next((j for j, (a, b) in enumerate(spans) if a <= t < b), None)
            if part is None:
                if kernel:
                    continue
                if b"OnConnectChangedCallBack status:" in line or b"AfterApLinkedprocess, Receive bssid=" in line:
                    projector.hilog(line)
                # Only keep trailing playback evidence needed to close an in-flight event.
                # It is outside the scored interval and is not used as model input.
                if b"processBufferingEnded" in line or b"kCore" in line or b"enterbuffering" in line:
                    evt = prelabel._event(line)
                    actor = line[18:].split(None, 1)
                    if (evt and actor and (actor[0], *evt[:2]) in projector.open_playback
                            and evt[2] != b"BufferingStarted" and line[15:18].isdigit()):
                        for j, (_, stop) in enumerate(spans):
                            if stop <= t < stop + 60:
                                msg = projector.hilog(line)
                                if msg:
                                    parts[j].append(line[:18].decode("ascii") + " " + msg + "\n")
                continue
            if not line[15:18].isdigit():
                continue
            stamp = line[:18].decode("ascii")
            msg = kernel_message(line) if kernel else projector.hilog(line)
            half = (t, line[15] >= 53)
            if not kernel and previous_half != half:
                previous_half = half
                if not msg:
                    msg = "tick"  # Preserve observed time coverage without copying unrelated text.
            if msg:
                parts[part].append(stamp + " " + msg + "\n")
    for n, (span, lines) in enumerate(zip(spans, parts), 1):
        if not lines:
            continue
        file_time = wall(span[0]).replace("-", "").replace(":", "").replace(" ", "-")
        stem = "hilog_kmsg" if kernel else "hilog"
        name = f"{stem}.{n:03d}.{file_time}" + ("" if kernel else ".txt")
        (dest / name).write_bytes("".join(lines).encode("ascii"))


def pack(root, out):
    out.mkdir(parents=True, exist_ok=False)
    index = {}
    for pattern, key, spans in captures():
        device, = root.glob(pattern)
        for kernel in (False, True):
            project(device, out / key, spans, kernel)
        index[pattern] = key
        print(key, len(spans), flush=True)
    (out / "index.json").write_text(json.dumps({"devices": index}, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent / "上网慢日志")
    parser.add_argument("--out", type=Path, required=True, help="新建目录，禁止覆盖已有演示包")
    args = parser.parse_args()
    pack(args.root, args.out)
