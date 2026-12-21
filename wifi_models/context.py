"""Optional causal hilog inputs for the Wi-Fi model comparison."""
from collections import deque
from math import log1p

import numpy as np

from wifi_qoe.model import COMPACT
from wifi_qoe.rules import LOW_RX
from wifi_qoe.stream import HILOG, observed_features

LINK = ("ap_change", "link_break", "link_down")
TRAFFIC = ("quiet", "tx_with_low_rx")
RADIO = ("rssi", "load", "snr", "tx_speed", "rx_speed", "ppdu", "has_ppdu")
RELATIVE = ("rssi_drop", "load_rise", "rx_speed_drop", "ppdu", "has_ppdu")
QOE = ("qoe_level5", "has_qoe_level")
REDUCED = tuple(k for k in COMPACT if k not in ("rx_drop", "has_rtt"))
FIELDS = {
    "compact": COMPACT,
    "qoe": COMPACT + QOE,
    "reduced": REDUCED,
    "qoe_swap": REDUCED + QOE,
    "qoe_rtt": tuple(k for k in COMPACT if k not in ("app_rtt", "has_rtt")) + QOE,
    "qoe_link": COMPACT + LINK + QOE,
    "qoe_combined": COMPACT + LINK + TRAFFIC + RELATIVE + QOE,
    "link": COMPACT + LINK,
    "traffic": COMPACT + TRAFFIC,
    "radio": COMPACT + RADIO,
    "relative": COMPACT + RELATIVE,
    "combined": COMPACT + LINK + TRAFFIC + RELATIVE,
}


def context_rows(rows, fields):
    """Keep only the fact of an AP change. Never pass identifiers into the model."""
    recent = deque()
    last = previous = None
    for (t, x, down), bucket in observed_features(rows):
        broken = bool(bucket.get("main_disconnect") or bucket.get("disconnect"))
        if last != t - 1 or broken or down or x is None:
            previous = None
            recent.clear()
        last = t
        if x is None:
            yield t, None, down
            continue
        v = dict(zip(HILOG, x))
        changed = False
        if not down and not broken:
            for link, ts, _, _ in bucket["polls"]:
                ap = link[0].strip().lower()
                if ap in (b"", b"00:00:00:00:00:00", b"<private>"):
                    previous = None
                    recent.clear()
                    continue
                if previous and previous[0] != ap:
                    changed |= 0 < ts - previous[1] <= 4
                    recent.clear()
                previous = ap, ts
        while recent and recent[0][0] <= t - 15:
            recent.popleft()
        if bucket["polls"] and not down and not broken:
            recent.append((t, v["rssi"], v["load"], v["rx_speed"]))
        valid = v["has_delta"] and not (down or broken or changed)
        # Only the last valid Wi-Fi application report in this second. No carry-forward.
        level = bucket["report"][1] if "report" in bucket and not (down or broken) else None
        v.update(qoe_level5=level == 5, has_qoe_level=level in (4, 5))
        v.update(ap_change=changed, link_break=broken, link_down=down,
                 quiet=valid and v["rx_pps"] == v["tx_pps"] == 0,
                 tx_with_low_rx=valid and v["tx_pps"] > 0 and v["rx"] < log1p(LOW_RX),
                 rssi_drop=max((r[1] for r in recent), default=v["rssi"]) - v["rssi"],
                 load_rise=v["load"] - min((r[2] for r in recent), default=v["load"]),
                 rx_speed_drop=max((r[3] for r in recent), default=v["rx_speed"]) - v["rx_speed"])
        yield t, np.array([v[k] for k in fields], dtype=np.float32), down
