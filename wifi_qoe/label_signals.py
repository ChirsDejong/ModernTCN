"""Network context for human review. No measurement here is a playback label."""
from pathlib import Path

from .kmsg import wlan0_kmsg
from .stream import primary, recordings


def extract(device: Path) -> dict[int, dict]:
    """Return one row per observed hilog second, even without usable WiFi counters."""
    kernel = device / "kmsg"
    rows = recordings(device, kernel if any(kernel.glob("hilog_kmsg.*")) else None)
    result = {}
    previous = last = None
    for t, bucket in primary(rows):
        down = bucket["down"]
        if last is None or t != last + 1 or down or bucket.get("disconnect"):
            previous = None
        last = t
        rx = kib = None
        k = {}
        for link, stamp, _, counts in bucket["polls"]:
            # Use the last main poll and its immediate predecessor, as in stream.features.
            rx = kib = None
            if not down and previous and link == previous[0]:
                dt = round(stamp - previous[1], 3)
                delta = [a - b for a, b in zip(counts, previous[2])]
                if 0.2 <= dt <= 4 and min(delta) >= 0:
                    rx = round(delta[2] / dt, 2)
                    kib = round(delta[0] / dt / 1024, 2)
            previous = None if down else (link, stamp, counts)
        if bucket["polls"]:
            k = wlan0_kmsg(bucket.get("kernel", []), bucket["polls"][-1][2][:3])
        result[t] = dict(rx=rx, kib=kib, scan=bool(bucket.get("scan")), down=down,
                         k=bool(k), kscan=k.get("k_scan_start", 0),
                         kms=k.get("k_scan_ms", 0), roam=k.get("k_roam", 0))
    return result
