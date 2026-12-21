"""Decisions for the current-second field trial. No label or future inputs."""
from math import isnan, log1p


def warming_up(window):
    """A cold start or a gap leaves NaN padding until three samples are present."""
    return len(window) < 3 or isnan(window[-3, 0])


def has_packets(window, fields):
    """The whole history may consist of padding, idle polls or missing deltas."""
    valid = window[:, fields.index("has_delta")] == 1
    return bool(((window[:, fields.index("rx_pps")] > 0)
                 | (window[:, fields.index("tx_pps")] > 0))[valid].any())


def low_return(row, fields):
    """An active sender with very little downlink in this valid interval."""
    return bool(row[fields.index("has_delta")] == 1 and row[fields.index("tx_pps")] > 0
                and row[fields.index("rx")] < row.dtype.type(log1p(8192)))


def decision(name, score, base, level, active, outage, little_rx, *, warming=False):
    """ModernTCN uses its checkpoint cutoff. Only the trees use extra evidence."""
    if level not in (None, 4, 5):
        raise ValueError("应用等级只接受 4、5 或缺报 None")
    if name == "modern_tcn":
        if warming:
            return None, float(base), "warming"
        return bool(score >= base), float(base), "model"
    cut = float(base) + {"hist_gbdt": -0.10, "catboost": -0.05}[name]
    if not active:
        return False, cut, "idle"
    if score >= cut:
        return True, cut, "model"
    if outage:
        return True, cut, "ap"
    if level == 5 and little_rx:
        return True, cut, "level"
    return False, cut, "model"


def trial_frame(row, base, report):
    """Use the same fixed scores for offline replay and the USB view."""
    level = report[1] if report else None
    # Use the decision taken before the dashboard rounded the displayed score.
    warming = row["state"] == "warming"
    modern = (None if warming else row["fixed_bad"], float(base), "warming" if warming else "model")
    result = {"modern_tcn": modern}
    for name, tree in row["trees"].items():
        result[name] = decision(name, tree["score"], tree["threshold"], level, row["active_window"],
                                row.get("outage_hint", False), row["low_return"])
    return result
