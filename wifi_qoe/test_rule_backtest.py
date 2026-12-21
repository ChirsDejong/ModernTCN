import tempfile
import unittest
from pathlib import Path

import numpy as np

from wifi_qoe.rule_backtest import compare_qoe, model_flags, replay, select_rate, summarize
from wifi_qoe.rules import packet_rules


def sample(t, rx, tx, *, link=0, offset=0.2, down=False):
    counts = (rx*1000, tx*100, rx, tx, 0)
    return t, dict(polls=[(link, t+offset, None, counts)], down=down)


class RuleBacktestTest(unittest.TestCase):
    def test_fixed_cutoff_respects_warmup_gaps_and_fold_threshold(self):
        samples = [(t, np.zeros(15), False) for t in (0, 1, 2, 3, 8)]
        archived = {t: [score, None, .2, None] for t, score in zip((0, 1, 2, 3, 8), (.8, .8, .63, .62, .8))}
        fold = {"thresholds": [.63, .52], "window": 5}
        flags = [f for _, f in model_flags(samples, None, 0, 9, archived, fold)]
        self.assertEqual([f["model"] for f in flags], [None, None, 1, 0, None])
        self.assertTrue(all(f["threshold"] == .63 and not f["held"] for f in flags))

    def test_qoe_uses_first_pro_event_time_not_application_or_dps_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "hilog.000.20261119-200200.txt").write_bytes(
                b"11-19 20:02:00.120 networkQoeChanged:level=5,channel=2\n"
                b"11-19 20:02:01.050 WifiNetworkMgrExt: detect qoe slow, notify dps\n"
                b"11-19 20:02:01.230 WifiProService: WIFIPRO_QOE_SLOW received\n"
                b"11-19 20:02:01.250 WifiProStateMachine: wifi to wifi, app qoe slow\n"
                b"11-19 20:02:01.910 networkQoeChanged:level=4,channel=2\n"
                b"11-19 20:02:02.150 WifiNetworkMgrExt: detect qoe slow, notify dps\n")
            _, records = replay(path)
        self.assertEqual([(r["qoe_slow"], r["qoe_ms"]) for r in records.values()],
                         [(0, 120), (1, 230), (None, None)])

    def test_two_way_comparison_never_requires_packet_rule_or_assumes_missing_is_good(self):
        rows = {("s", i): dict(target=y, current=m, qoe_slow=q, zero=None)
                for i, (y, m, q) in enumerate([(0, 0, 1), (1, 1, 0), (1, 1, 1), (1, 1, None),
                                               (0, None, 1), (-1, 1, 0), (0, 0, 0)])}
        summary, events = compare_qoe(rows, [("s", 1, 4)], "current")
        first, second = summary
        self.assertEqual((first["labelled"], first["available"], first["common"]), (6, 5, 4))
        self.assertEqual((first["tp"], first["fp"], first["fn"], first["tn"]), (2, 0, 0, 2))
        self.assertEqual((second["tp"], second["fp"], second["fn"], second["tn"]), (1, 1, 1, 1))
        self.assertEqual((first["f1"], second["f1"]), (1, .5))
        self.assertEqual((events[0]["strategy_delay_s"], events[0]["native_delay_s"]), (1, 2))

    def test_qoe_event_distinguishes_prior_alarm_from_uncovered_event(self):
        rows = {("s", i): dict(target=y, current=m, qoe_slow=q)
                for i, (y,m,q) in enumerate([(0, 1, 0), (1, 1, 1), (1, 0, None)])}
        summary, events = compare_qoe(rows, [("s", 1, 1.5), ("s", 2, 3)], "current")
        self.assertEqual((summary[0]["hits"], summary[0]["by_end"], summary[0]["covered_events"]), (1, 0, 1))
        self.assertIsNone(events[0]["strategy_delay_s"])
        self.assertEqual(events[0]["strategy_status"], "prior")
        self.assertEqual(events[1]["native_status"], "unavailable")

    def test_packet_count_is_not_rounded_rate_or_idle(self):
        rows = [sample(0, 0, 0), sample(1, 0, 2, offset=.6), sample(2, 0, 4, offset=.6),
                sample(3, 1, 6, offset=.6), sample(4, 1, 6, offset=.6)]
        flags = dict(packet_rules(rows))
        self.assertIsNone(flags[0]["zero"])
        self.assertEqual([flags[t]["zero"] for t in range(1, 5)], [1, 1, 0, 0])
        self.assertEqual([flags[t]["zero2"] for t in range(1, 5)], [0, 1, 0, 0])
        self.assertEqual([flags[t]["thin2"] for t in range(1, 5)], [0, 1, 1, 0])
        self.assertEqual(flags[4]["sustained"], 1)

    def test_gap_disconnect_switch_and_counter_rollback_break_history(self):
        rows = [sample(0, 0, 0), sample(1, 0, 2), sample(3, 0, 4), sample(4, 0, 6),
                sample(5, 0, 8, down=True), sample(6, 0, 10), sample(7, 0, 0),
                sample(8, 0, 2, link=1), sample(9, 0, 4, link=1)]
        flags = dict(packet_rules(rows))
        for t in (3, 5, 6, 7, 8):
            self.assertIsNone(flags[t]["combined"])
        self.assertEqual(flags[4]["zero2"], 0)
        self.assertEqual(flags[9]["zero2"], 0)

    def test_use_whole_high_rate_second_and_reject_midsecond_link_change(self):
        t, b = sample(1, 0, 2)
        b["polls"].insert(0, sample(1, 0, 1, offset=.1)[1]["polls"][0])
        self.assertEqual(dict(packet_rules([sample(0, 0, 0), (t, b)]))[1]["zero"], 1)
        b["polls"][0] = sample(1, 0, 1, offset=.1, link=3)[1]["polls"][0]
        self.assertIsNone(dict(packet_rules([sample(0, 0, 0), (t, b)]))[1]["zero"])

    def test_low_traffic_does_not_require_a_trained_score(self):
        rows = [sample(t, n, 0) for t, n in enumerate((0, 300, 350, 400, 450))]
        flags = dict(packet_rules(rows))
        self.assertEqual(flags[3]["combined"], 0)
        self.assertEqual(flags[4]["fast_rx"], 1)
        self.assertEqual(flags[4]["combined"], 1)

    def test_same_second_pairing_excludes_ignored_and_unknown(self):
        series = {("s", i): dict(target=y, zero=z, model=m) for i, (y,z,m) in enumerate(
                  [(-1, 1, 0), (0, 1, None), (1, None, 1), (1, 1, 1), (0, 0, 0)])}
        events = [("s", 2.8, 3.9)]
        full = summarize(series, events, "zero")
        self.assertEqual((full["positive"], full["covered_positive"], full["fp"]), (2, 1, 1))
        paired = summarize(series, events, "zero", ("zero", "model"))
        self.assertEqual((paired["positive"], paired["negative"], paired["fp"]), (1, 1, 0))
        self.assertEqual((paired["hits"], paired["by_end"], paired["median_delay"]), (1, 0, None))

    def test_previous_alarm_is_not_a_new_detection(self):
        rows = {("s", i): dict(target=int(i > 0), zero=1) for i in range(3)}
        result = summarize(rows, [("s", 1, 3)], "zero")
        self.assertEqual((result["hits"], result["prior_alarm"], result["median_delay"]), (1, 1, None))
        rows["s", 0]["zero"] = 0
        self.assertEqual(summarize(rows, [("s", 1, 3)], "zero")["median_delay"], 1)

    def test_low_rate_grid_rejects_high_false_alarm_rate_and_missing_rows(self):
        rows = [dict(target=1, rx_Bps=20), dict(target=1, rx_Bps=180),
                dict(target=-1, rx_Bps=0), dict(target=1)] + [dict(target=0, rx_Bps=150)]*10
        cut, grid = select_rate(rows)
        self.assertEqual(cut, 128)
        self.assertEqual(sum(x["selected"] for x in grid), 1)
        self.assertEqual((grid[0]["positive"], grid[0]["negative"]), (2, 10))
