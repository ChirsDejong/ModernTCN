"""Optional current-second check shared by the live, replay and ONNX clients."""
from math import expm1, log1p


LOW_RX = 2048


def outage_hint(window, fields):
    """Suspected upstream outage on a connected link. Use only unscaled log1p inputs."""
    if window is None or len(window) < 6:
        return False
    recent = window[-6:]
    valid = recent[:, fields.index("has_delta")] == 1
    if (not valid[-1] or valid.sum() < 5
            or not (valid | (recent[:, fields.index("poll_age")] == 1)).all()
            or recent[:, fields.index("wpa")].any() or recent[:, fields.index("disconnect")].any()):
        return False
    rows = recent[valid]
    if not (rows[:, fields.index("rx")] < log1p(LOW_RX)).all():
        return False
    tx = rows[:, fields.index("tx_pps")]
    if (tx > 0).sum() < 2:
        return False
    # Require a recent active download or repeated sends with very few replies.
    # Stop the download history at a link change, counter reset or cold padding.
    peaks = 0
    for row in window[-15:-6][::-1]:
        if row[fields.index("wpa")] or row[fields.index("disconnect")]:
            break
        if row[fields.index("has_delta")] != 1:
            if row[fields.index("poll_age")] == 1:
                continue
            break
        peaks += int(row[fields.index("rx")] >= log1p(512 * 1024))
    sent = sum(map(expm1, tx))
    received = sum(map(expm1, rows[:, fields.index("rx_pps")]))
    return peaks >= 2 or (sent >= 6 and sent > 3 * received)
