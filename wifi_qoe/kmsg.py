"""Per-second MPXX observations for the current wlan0 SignalPoll only."""

import re


KMSG_FIELDS = ("k_station", "k_station_cost", "k_scan_start", "k_scan_ms", "k_roam")

_VAP = re.compile(rb"\[vap:([1-9]\d*)\]")
_STATION = re.compile(
    rb"wal_cfg80211_get_station::rssi\[(-?\d+)\] chload\[(\d+)\] "
    rb"noise\[(-?\d+)\] snr\[(-?\d+)\]"
)
_COST = re.compile(rb"wal_cfg80211_get_station::cost_time\[(\d+)\]")
_SCAN_MS = re.compile(rb"duration time:(\d+)ms")
_ROAM = re.compile(rb"hmac_roam_main_change_state::\[0\]->\[[14]\]")


def parse_kmsg(line: bytes) -> dict:
    """Collect per-VAP data. No VAP number is assumed to be wlan0."""
    if b"[MPXX]" not in line or not (vap := _VAP.search(line)):
        return {}
    key = int(vap[1])
    if b"wal_cfg80211_get_station::" in line:
        if match := _STATION.search(line):
            rssi, load, noise, snr = map(int, match.groups())
            # Missing measurements can carry rssi[100] noise[-128] snr[0].
            if -128 < rssi < 0 and -128 < noise < 0 and load <= 1000:
                return {"vap": key, "signal": (rssi, load, snr)}
        elif match := _COST.search(line):
            return {"vap": key, "k_station_cost": int(match[1])}
    elif b"hmac_scan_print_scan_params::Now Scan" in line:
        return {"vap": key, "k_scan_start": 1}
    elif b"hmac_scan_print_scan_record_info::scan comp" in line:
        # Elapsed scan time includes time on the home channel. Only use it
        # when completion is reported, never backfill it at scan start.
        if match := _SCAN_MS.search(line):
            return {"vap": key, "k_scan_ms": int(match[1])}
    elif _ROAM.search(line):
        return {"vap": key, "k_roam": 1}
    return {}


def wlan0_kmsg(observations, signal):
    """Match exactly one same-second sample to wlan0's (RSSI, load, SNR)."""
    matches = [o["vap"] for o in observations if o.get("signal") == signal]
    if len(matches) != 1:
        return {}
    features = {"k_station": 1}
    for obs in observations:
        if obs["vap"] != matches[0]:
            continue
        if "k_station_cost" in obs:
            features["k_station_cost"] = obs["k_station_cost"]
        for key in ("k_scan_start", "k_scan_ms", "k_roam"):
            if key in obs:
                features[key] = features.get(key, 0) + obs[key]
    return features
