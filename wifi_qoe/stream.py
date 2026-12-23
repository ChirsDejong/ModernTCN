"""One pass over the raw streams. Only observations available by second end are used."""

import heapq
import re
from collections import deque
from datetime import datetime, timedelta
from itertools import groupby, pairwise
from math import log1p
from pathlib import Path

from .kmsg import KMSG_FIELDS, parse_kmsg, wlan0_kmsg


EPOCH = datetime(1970, 1, 1)  # local wall-clock seconds throughout, independent of host TZ
STAMP = re.compile(rb"^\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}")
FILE_TIME = re.compile(r"(20\d{6})-\d{6}")
NUMBERS = re.compile(rb"\b(\w+):(-?\d+(?:\.\d+)?)")
COUNTERS = (b"rxBytes", b"txBytes", b"rxPackets", b"txPackets", b"txFailed")
SIGNAL = (b"rssi", b"chload", b"snr", b"ulDelay", b"txLinkSpeed", b"rxLinkSpeed")
HILOG = ("rssi", "load", "snr", "ul_delay", "tx_speed", "rx_speed", "poll_age",
         "rx", "tx", "rx_pps", "tx_pps", "tx_fail", "has_delta", "rx_drop",
         "ppdu", "has_ppdu", "rtt", "app_rtt", "has_rtt", "scan", "wpa", "disconnect")
FUSED = HILOG + KMSG_FIELDS
CALLBACK = re.compile(rb"OnConnectChangedCallBack status:([12]), code=\d+, bssid=([^,]+),\s+instId=([01])")
LINKED = re.compile(rb"AfterApLinkedprocess, Receive bssid=(\S+) m_instId = ([01])")
INTERFACE = re.compile(rb"(?:ifName|ifaceName|iface)\s*[:=]\s*(wlan\d+)\b")
PRO_REPORT = re.compile(rb"\bWifiProService:\s*(?:\[[^\]]*\]\s*)?WIFIPRO_QOE_SLOW received\s*$")
PRO_STATE = re.compile(rb"\bWifiProStateMachine:\s*(?:\[[^\]]*\]\s*)?"
                       rb"(?:WifiHasNetState-msgCode=13 is received\.|wifi to wifi, app qoe slow)\s*$")
SLOW_EVENTS = ("QOE_SLOW", "APP_SLOW")
# communication_wifi MODE_STATE_OPEN=1, MODE_STATE_CLOSE=2. The scan snapshot also prints a legend.
SCREEN_EVENT = re.compile(
    rb"(?:^|[\s/])(?:(?:StaInterface:\s*(?:\[[^]]*\]\s*)?Enter OnScreenStateChanged, screenState="
    rb"|ScanInterface:\s*(?:\[[^]]*\]\s*)?Enter ScanInterface::OnScreenStateChanged, screenState="
    rb"|ScanService:\s*(?:\[[^]]*\]\s*)?Screen state\(1:OPEN, 2:CLOSE\): )([12])\."
    rb"|StaStateMachine:\s*(?:\[[^]]*\]\s*)?(?:ClosedState::)?DealScreenStateChangedEvent, "
    rb"Receive msg: screenState=([12]))\s*$"
)


def lag_event(line):
    """Name the observed stage without inferring the timestamp of the other stage."""
    # HandleQoeReport forwards WIFIPRO_QOE_SLOW as EVENT_QOE_APP_SLOW (13).
    if b"WifiProService:" in line and PRO_REPORT.search(line):
        return "QOE_SLOW"
    if b"WifiProStateMachine:" in line and PRO_STATE.search(line):
        return "APP_SLOW"
    return None


def seconds(value):
    return (datetime.fromisoformat(value) - EPOCH).total_seconds()


def wall(t):
    return (EPOCH + timedelta(seconds=int(t))).isoformat(" ")


def native_qoe(line, data):
    """Wi-Fi channel decision only. The app and cellular classifiers are separate."""
    if (b"AdaBoostPredict# Ada,index:2," not in line or b"rssi" not in data
            or data.get(b"NisPsSlow") not in (b"0", b"1")):
        return None
    score = data.get(b"NProba", b"")
    return int(data[b"NisPsSlow"]), int(score) if score.isdigit() and int(score) <= 1000 else None


def qoe_slow(report, lag=None):
    """Observed WiFi Pro event. Zero means a Wi-Fi report without a matching event."""
    # WifiNetworkMgrExt::OnQoeChangedInWifiPro also gates level 5 on screen, UID,
    # OTA reason, traffic channel, repeat count, signal and rates. Slices don't
    # retain those fields. Only accept the downstream event as a positive.
    if lag is not None and lag[1] & 1:
        return "1"
    return "0" if report is not None and report[1] in (4, 5) else "NA"


def wifi_qoe_level(line):
    """App QoE consumed by WifiNetworkMgrExt, only while Wi-Fi carries most packets."""
    payload = line.partition(b"networkQoeChanged:")[2].strip()
    if payload.startswith(b"level="):  # De-identified replay slice.
        match = re.fullmatch(rb"level=([45]),channel=2", payload)
        return int(match[1]) if match else None
    # NetMgrEnhanced logs a 10-field header, then 18 fields per link and optional [details].
    fields = [v.strip() for v in payload.partition(b"[")[0].rstrip(b", ").split(b",")]
    if len(fields) < 10 or fields[8] not in (b"1", b"2") or len(fields) != 10 + 18 * int(fields[8]):
        return None
    # qoeLevel is the third header field. Per-link levels can disagree with it.
    if fields[9] == b"2" and b"2" in fields[10::18] and fields[2] in (b"4", b"5"):
        return int(fields[2])
    return None


def buckets(streams, source, on_signal=None, half=False):
    """Emit closed seconds. Discard lines arriving after their second was emitted."""
    current = None
    prefix = None
    interfaces = {}
    for lines, year in streams:
        for line in lines:
            if line[:14] != prefix or (half and (line[15:16] >= b"5") != bool(current % 1)):
                if not STAMP.match(line):
                    continue
                try:
                    t = int(seconds(f"{year}-{line[:14].decode('ascii')}"))
                    if half and line[15:16] >= b"5":
                        t += 0.5
                except ValueError:
                    continue
                if current is not None and t < current:
                    continue
                if current is not None:
                    yield current, bucket
                if current is not None and t > current + 4:
                    interfaces.clear()
                current, prefix = t, line[:14]
                bucket = {"polls": [], "ai": {}, "rtts": []}
            if source == "kmsg" or (source == "mixed" and line[19:20] == b"<"):
                if obs := parse_kmsg(line):
                    bucket.setdefault("kernel", []).append(obs)
                continue

            bucket["hilog"] = 1
            if b"OnConnectChangedCallBack status:" in line:
                if m := CALLBACK.search(line):
                    interfaces[m[3]] = m[2] if m[1] == b"1" else None
                    if m[3] == b"0":
                        bucket["connected"] = m[1] == b"1"
                        if not bucket["connected"]:
                            # Preserve an interruption even if a later callback reconnects this second.
                            # The model's disconnect column is reserved for CTRL-EVENT-DISCONNECTED.
                            bucket["main_disconnect"] = True
                            if on_signal:
                                on_signal(current, line, bucket)
            elif b"AfterApLinkedprocess, Receive bssid=" in line:
                if m := LINKED.search(line):
                    interfaces[m[2]] = m[1]
                    if m[2] == b"0":
                        bucket["connected"] = True
            elif b"StaStateMachine: SignalPoll,bssid:" in line:
                data = dict(NUMBERS.findall(line))
                if not all(k in data for k in SIGNAL + COUNTERS) or not line[15:18].isdigit():
                    continue
                # A radio switch can jump to another counter bank even on the same BSSID.
                link = (line.split(b"bssid:", 1)[1].split(b",", 1)[0], data.get(b"networkId"),
                        data.get(b"freq"), data.get(b"wifiLinkType"))
                iface = INTERFACE.search(line)
                if link[0] == interfaces.get(b"1") or (iface and iface[1] != b"wlan0"):
                    continue
                main = link[0] == interfaces.get(b"0") or iface is not None
                signal = tuple(float(data[k]) for k in SIGNAL)
                counts = tuple(int(data[k]) for k in COUNTERS if data[k].isdigit())
                if -128 < signal[0] < 0 and len(counts) == len(COUNTERS):
                    bucket["polls"].append((link, int(current) + int(line[15:18]) / 1000, signal, counts, main))
                    if on_signal:
                        on_signal(current, line, bucket)
            elif b"AIWifiInfo:txRate:" in line:
                data = dict(NUMBERS.findall(line))
                retry = float(data.get(b"ppduPer", -1))
                if all(data.get(k, b"").isdigit() for k in COUNTERS[:4]):
                    signature = tuple(int(data[k]) for k in COUNTERS[:4])
                    valid = 0 <= retry <= 1 and float(data.get(b"txPpduRetryCnt", 0)) > 0
                    bucket["ai"][signature] = retry if valid else None
                    if on_signal:
                        on_signal(current, line, bucket)
            elif event := lag_event(line):
                if line[15:18].isdigit():
                    ms = int(line[15:18])
                    events = bucket.setdefault("slow_events", {})
                    events[event] = min(events.get(event, ms), ms)
                    # CLI and historical backtests count either stage only once.
                    marker = (ms, 1)
                    bucket["lag"] = min(bucket.get("lag", marker), marker)
            elif b"networkQoeChanged:" in line:
                level = wifi_qoe_level(line)
                if level is not None and line[15:18].isdigit():
                    ms = int(line[15:18])
                    if "report" not in bucket or ms >= bucket["report"][0]:
                        bucket["report"] = (ms, level)
            elif b"AdaBoostPredict# Ada" in line and b",index:2," in line and b",rssi:" in line:
                data = dict(NUMBERS.findall(line))
                # Separate display evidence, including decisions with no usable RTT.
                decision = native_qoe(line, data)
                if decision is not None and line[15:18].isdigit():
                    ms = int(line[15:18])
                    if "qoe" not in bucket or ms >= bucket["qoe"][0]:
                        bucket["qoe"] = (ms, *decision)
                rtt = float(data.get(b"rtt", 0))
                if 0 < rtt < 60000:
                    signature = tuple(float(data.get(k, -999)) for k in (b"rssi", b"chload", b"uldelay"))
                    bucket["rtts"].append((signature, "app_rtt" if b"Ada_app," in line else "rtt", rtt))
            elif b"wlan0: Event SCAN_STARTED" in line:
                bucket["scan"] = 1
            elif b"wlan0: State: " in line:
                bucket["wpa"] = 1
            elif b"wlan0: CTRL-EVENT-DISCONNECTED" in line:
                bucket["disconnect"] = 1
                bucket["connected"] = False
                if on_signal:
                    on_signal(current, line, bucket)
            elif b"wlan0: CTRL-EVENT-CONNECTED" in line:
                bucket["connected"] = True
            elif b"screenState=" in line or b"Screen state(1:OPEN," in line:
                if line[15:18].isdigit() and (m := SCREEN_EVENT.search(line)):
                    event = "screen_on" if (m[1] or m[2]) == b"1" else "screen_off"
                    bucket.setdefault("screen", []).append((int(line[15:18]), event))
    if current is not None:
        yield current, bucket


def file_streams(path, pattern, year=None):
    files = [path] if path.is_file() else list(path.glob(pattern))
    if not files:
        raise FileNotFoundError(f"{path} 下没有 {pattern}")

    def date(p):
        m = FILE_TIME.search(p.name)
        return m[0] if m else ""

    for p in sorted(files, key=date):
        stamp = date(p)
        if not stamp and not year:
            raise ValueError("文件名缺少年份，请提供 --year")
        with p.open("rb") as f:
            yield f, int(stamp[:4]) if stamp else year


def recordings(path, kmsg=None, year=None, on_signal=None):
    path = Path(path)
    if (path / "hilog").is_dir():
        path = path / "hilog"
    hi = buckets(file_streams(path, "hilog.*.txt", year), "hilog", on_signal)
    if kmsg is None:
        yield from hi
        return
    kernel = buckets(file_streams(Path(kmsg), "hilog_kmsg.*", year), "kmsg")
    for t, items in groupby(heapq.merge(hi, kernel, key=lambda v: v[0]), key=lambda v: v[0]):
        combined = {}
        for _, b in items:
            if b.get("hilog"):
                combined.update(b)
            else:
                combined["kernel"] = b.get("kernel", [])
        if combined.get("hilog"):
            yield t, combined


def primary(rows):
    """Bind by interface events or identical AIWiFi counters, never by band or traffic."""
    bound = None
    last = None
    for t, b in rows:
        if last is None or t != last + 1:
            bound, down = None, False
        if "connected" in b:
            down = not b["connected"]
            if down:
                bound = None
        last = t
        selected = []
        for link, ts, signal, counts, main in b["polls"]:
            if not (main or counts[:4] in b["ai"] or link[:2] == bound):
                continue
            bound = link[:2]
            if "connected" not in b:
                down = False
            selected.append((link, ts, signal, counts))
        b["down"] = down
        b["polls"] = selected
        yield t, b


def features(rows, *, state=None, on_disconnect=None):
    """Keep causal history. No polling means unknown, not good."""
    for row, _ in observed_features(rows, state=state, on_disconnect=on_disconnect):
        yield row


def observed_features(rows, *, state=None, on_disconnect=None):
    """Pair model inputs with their closed bucket for independent dashboard evidence."""
    if state is None:
        state = FeatureState()
    for t, b in primary(rows):
        yield state.update(t, b, on_disconnect=on_disconnect), b


class FeatureState:
    """One device's feature history, advanced once per closed observation second."""

    def __init__(self):
        self.history = deque(maxlen=12)
        self.signatures = deque(maxlen=4)
        self.previous = self.last_poll = self.last_t = self.signal = None

    @staticmethod
    def frequent(samples):
        # An isolated extra poll on a roam is common even in a 1 Hz log.
        return sum(a[0] == b[0] and 0 < round(b[1] - a[1], 3) < 0.2
                   for a, b in pairwise(samples)) >= 2

    @staticmethod
    def counter_rates(previous, polls):
        """Keep the trained one-second scale for a burst of sub-200 ms polls."""
        if not polls:
            return None
        samples = ([previous] if previous else []) + [(link, ts, counts) for link, ts, _, counts in polls]
        if not FeatureState.frequent(samples):
            samples = samples[-2:]
        elif previous is None:
            return None
        elapsed = samples[-1][1] - samples[0][1]
        if not 0.2 <= elapsed <= 4:
            return None
        # Even a temporary counter bank change invalidates the endpoint difference.
        for a, b in pairwise(samples):
            if a[0] != b[0] or a[1] > b[1] or any(x > y for x, y in zip(a[2], b[2])):
                return None
        return [(n - p) / elapsed for n, p in zip(samples[-1][2], samples[0][2])]

    def update(self, t, b, *, on_disconnect=None):
        if b.get("main_disconnect") and on_disconnect:
            on_disconnect(t)
        if self.last_t is None or t != self.last_t + 1:
            self.previous = self.last_poll = None
            self.signatures.clear()
            self.history.clear()
        self.last_t = t
        polls = b["polls"]
        delta = self.counter_rates(self.previous, polls)
        retry = None
        if polls:
            # Keep a high-rate burst together so early RTT matches survive until settlement.
            signatures = [(s[0], s[1], s[3]) for _, _, s, _ in polls]
            if self.frequent(polls):
                self.signatures.append((t, signatures))
            else:
                self.signatures.extend((t, [sig]) for sig in signatures)
            link, ts, signal, counts = polls[-1]
            self.previous = link, ts, counts
            retry = b["ai"].get(counts[:4])
            self.signal = signal
            self.last_poll = t
        if self.last_poll is None or t - self.last_poll > 4:
            self.history.clear()
            return t, None, b["down"]
        for signature, name, value in b["rtts"]:
            if any(t - sec <= 2 and signature in group for sec, group in self.signatures):
                b[name] = value
        rssi, load, snr, delay, tx_speed, rx_speed = self.signal
        rx, tx, rx_pps, tx_pps, fail = delta or (0,) * 5
        drop = max(0, log1p(max(self.history, default=0)) - log1p(rx)) if delta else 0
        if delta:
            self.history.append(rx)
        values = (rssi, load, snr, log1p(max(delay, 0)), log1p(max(tx_speed, 0)),
                  log1p(max(rx_speed, 0)), t - self.last_poll, log1p(rx), log1p(tx),
                  log1p(rx_pps), log1p(tx_pps), log1p(fail), int(delta is not None), drop,
                  retry or 0, int(retry is not None), log1p(b.get("rtt", 0)),
                  log1p(b.get("app_rtt", 0)), int("rtt" in b or "app_rtt" in b),
                  b.get("scan", 0), b.get("wpa", 0), b.get("disconnect", 0))
        k = wlan0_kmsg(b.get("kernel", []), self.signal[:3]) if t == self.last_poll else {}
        kernel = tuple(log1p(max(0, k.get(name, 0))) if name in ("k_scan_ms", "k_station_cost")
                       else k.get(name, 0) for name in KMSG_FIELDS)
        return t, values + kernel, b["down"]
