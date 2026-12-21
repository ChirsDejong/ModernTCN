"""Network context for human review. No measurement here is a playback label."""
from pathlib import Path

from .kmsg import wlan0_kmsg
from .stream import FeatureState, primary, recordings


def extract(device: Path, year=None) -> dict[int, dict]:
    """Return one row per observed hilog second, even without usable WiFi counters."""
    kernel = device / "kmsg"
    rows = recordings(device, kernel if any(kernel.glob("hilog_kmsg.*")) else None, year=year)
    result = {}
    previous = last = None
    for t, bucket in primary(rows):
        down = bucket["down"]
        if last is None or t != last + 1 or down or bucket.get("disconnect"):
            previous = None
        last = t
        rx = kib = None
        k = {}
        if bucket["polls"]:
            rates = FeatureState.counter_rates(previous, bucket["polls"])
            if not down and rates:
                rx = round(rates[2], 2)
                kib = round(rates[0] / 1024, 2)
            link, stamp, signal, counts = bucket["polls"][-1]
            previous = None if down else (link, stamp, counts)
            k = wlan0_kmsg(bucket.get("kernel", []), signal[:3])
        result[t] = dict(rx=rx, kib=kib, scan=bool(bucket.get("scan")), down=down,
                         k=bool(k), kscan=k.get("k_scan_start", 0),
                         kms=k.get("k_scan_ms", 0), roam=k.get("k_roam", 0))
    return result
