"""Causal receive-rate hints. Inputs come from the main interface only."""
from collections import deque
from statistics import median


class FastRx:
    """One instance per device. No application traffic report or model score is read."""

    def __init__(self):
        self.history = deque(maxlen=16)  # t-15 through t inclusive

    def update(self, t, rx_Bps, rx_pps, fresh, focus=None):
        """Return (focused-app hint, link-only hint). Each is 1, 0 or unavailable (None).

        t is the integer observation second. Use the last poll of each second,
        with unrounded receive byte and packet deltas divided by elapsed seconds.
        fresh requires a consistent link, valid counters and a 0.75–1.5 s interval.
        Repeated updates in the same second replace the earlier observation.
        """
        if self.history and t == self.history[-1][0]:
            self.history.pop()
        if self.history and t != self.history[-1][0] + 1:
            self.history.clear()
        valid = fresh and rx_Bps is not None and rx_pps is not None
        rate = round(rx_Bps) if valid else 0
        # The two rates cover the same interval, so their ratio is bytes per packet.
        active = (valid and 20 <= round(rx_pps, 2) <= 150 and 31250 <= rate <= 156250
                  and rx_Bps / rx_pps >= 700)
        self.history.append((t, rate, active, focus == 1))
        if not valid:
            return None, None

        link = focused = 0
        recent = list(self.history)[-3:]
        if len(recent) == 3 and all(row[2] for row in recent):
            rates = [row[1] for row in recent]
            if max(rates) <= 1.6 * min(rates):
                peak_threshold = 2 * median(rates)
                same_focus = True
                for ts, prior, _, in_focus in reversed(self.history):
                    same_focus = same_focus and in_focus
                    if ts < t - 2 and prior >= peak_threshold:
                        link, focused = 1, int(same_focus)
                        break
        return (focused if focus == 1 else None), link
