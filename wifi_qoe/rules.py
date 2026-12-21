"""Model-free rules on settled main-interface packet deltas."""
from collections import deque

from .fast_rx import FastRx
from .outage import LOW_RX


RULES = ("zero", "zero2", "thin", "thin2", "fast_rx", "sustained", "combined")


def packet_rules(rows):
    """Use the last primary poll per second. Never use scores, reports or labels as inputs."""
    previous = None
    fast = FastRx()
    recent = deque(maxlen=4)
    for t, b in rows:
        polls = b["polls"]
        interrupted = b["down"] or b.get("main_disconnect") or b.get("disconnect")
        poll = polls[-1] if polls and not interrupted else None
        valid = bool(poll and previous and previous[0] == t-1)
        if valid:
            prev = previous[1]
            start_counts = prev[3]
            dt = poll[1] - prev[1]
            valid = 0.75 <= dt <= 1.5
            for p in polls:
                if p[0] != prev[0] or p[1] < prev[1] or any(x < y for x, y in zip(p[3], prev[3])):
                    valid = False
                prev = p
        previous = (t, poll) if poll else None
        if not valid:
            recent.clear()
            fast = FastRx()
            yield t, dict.fromkeys(RULES)
            continue
        rx, _, received, sent, _ = (n-p for n, p in zip(poll[3], start_counts))
        zero = sent >= 2 and received == 0
        thin = sent >= 2 and received <= 1
        last = recent[-1] if recent else None
        recent.append((zero, thin, rx/dt < LOW_RX and not b.get("wpa"), sent > 0))
        sustained = (len(recent) == 4 and all(r[2] for r in recent)
                     and sum(r[3] for r in recent) >= 2)
        _, hint = fast.update(t, rx/dt, received/dt, True)
        flags = (zero, zero and last and last[0], thin, thin and last and last[1], hint,
                 sustained, zero or sustained or hint)
        yield t, dict(zip(RULES, (int(bool(flag)) for flag in flags)),
                      rx_packets=received, tx_packets=sent, rx_Bps=rx/dt,
                      poll_ms=round((poll[1]-t)*1000))
