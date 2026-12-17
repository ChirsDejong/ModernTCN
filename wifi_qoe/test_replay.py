import unittest
from unittest.mock import patch

import numpy as np
import torch

from wifi_qoe.fast import run
from wifi_qoe.half_second import interleaved
from wifi_qoe.panel import replay, strategy_replay
from wifi_qoe.predict import Predictor
from wifi_qoe.relative import RelativeRisk
from wifi_qoe.stream import FUSED, buckets, features
from wifi_qoe.test_qoe import START, line, poll, raw, tenth, vector


class ReplayTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_100ms_hints_use_a_rolling_second_across_clock_boundaries(self):
        emitted = []
        lines = [START] + [tenth(i) for i in range(30)]
        run([(lines, 2026)], lambda *r: emitted.append(r))
        self.assertEqual(len(emitted), 30)
        for i, (_, _, bps, pps, _) in enumerate(emitted[10:], 10):
            self.assertEqual(bps, (i*i - (i-10)**2)*100)
            self.assertEqual(pps, 10)

    def test_100ms_hint_does_not_span_a_counter_reset(self):
        lines = [START] + [tenth(i) for i in range(30)]
        lines[16] = tenth(15).replace(b"rxBytes:22500", b"rxBytes:0")
        emitted = []
        run([(lines, 2026)], lambda *r: emitted.append(r))
        self.assertTrue(all(r[2] is None for r in emitted[15:23]))
        self.assertEqual(emitted[-1][2], (29**2 - 19**2)*100)

    def test_change_of_radio_bank_is_not_a_download(self):
        first = poll(0, 100).replace(b"rssi:", b"freq:2462,wifiLinkType:3,rssi:")
        for extra in (b"freq:5180,wifiLinkType:3,", b"freq:2462,wifiLinkType:5,"):
            after = poll(1, 280000000).replace(b"rssi:", extra + b"rssi:")
            x = vector([START, first, after])
            self.assertEqual(x[FUSED.index("has_delta")], 0)
            result = []
            run([([START, first, after], 2026)], lambda *r: result.append(r))
            self.assertEqual(result[-1][-1], "数据不足")

    def test_alert_does_not_wait_for_second_end_or_application_stats(self):
        emitted = []
        def lines():
            yield START
            for sec, (b, p) in enumerate(((0, 5), (600000, 405), (700000, 505),
                                          (800000, 605), (900000, 705))):
                yield poll(sec, b).replace(b"rxPackets:5", f"rxPackets:{p}".encode())
                self.assertEqual(len(emitted), sec + 1)
            self.assertEqual(emitted[-1][-1], "持续低速")
            yield line(5, "wlan0: CTRL-EVENT-DISCONNECTED")
            self.assertEqual(emitted[-1][-1], "已断开")
        run([(lines(), 2026)], lambda *r: emitted.append(r))

    def test_interleaved_decisions_preserve_integer_phase_and_use_no_future(self):
        lines = []
        for sec in range(10):
            if not sec:
                lines.append(START)
            lines += [poll(sec, 20+sec*100), line(sec, "heartbeat").replace(b".250", b".700")]
        model = Predictor()
        standard = list(model.output(raw(lines)))
        fast = list(interleaved([(lines, 2026)], model))
        self.assertEqual(fast[::2], standard)
        self.assertEqual(len(fast), 19)
        altered = list(interleaved([(lines+[poll(10, 9999999)], 2026)], model))
        self.assertEqual(fast, altered[:len(fast)])
        self.assertEqual(fast[1][0]-fast[0][0], 0.5)

    def test_dashboard_times_only_actual_inferences(self):
        lines = [START, poll(0, 10), poll(1, 99), line(2, "wlan0: CTRL-EVENT-DISCONNECTED")]
        rows = list(features(raw(lines)))
        model = Predictor()
        start = rows[0][0]
        with patch("wifi_qoe.predict.perf_counter_ns", side_effect=[0, 125000, 500000, 1250000]):
            result = replay(model, rows, start, start + 4)
        self.assertEqual([r[4] for r in result[:2]], [.125, .75])
        self.assertIsNone(result[2][4])
        self.assertIsNone(result[3])

    def test_strategy_replay_uses_live_holds_but_never_scores_warmup_or_disconnects(self):
        lines = [START] + [poll(t, 10).replace(b"txPackets:2", f"txPackets:{t}".encode())
                           for t in range(8)] + [line(8, "wlan0: CTRL-EVENT-DISCONNECTED")]
        rows = list(features(raw(lines)))
        start = rows[0][0]
        for resets in (set(), {start+6}):
            scores = [np.array([.9 if t == 4 else .1, .4]) for t in range(8)]
            model = Predictor()
            with patch.object(model, "score", side_effect=scores) as calls:
                fixed, strategy = strategy_replay(model, rows, start, start+9, resets)
            self.assertEqual(calls.call_count, 8)
            self.assertEqual(strategy[:2], [None, None])
            self.assertIsNone(strategy[-1])
            self.assertEqual(fixed[5][1], 0)
            self.assertEqual(strategy[5][1], 1)
            self.assertTrue(strategy[5][7])
            self.assertEqual(strategy[5][4], fixed[5][4])
            self.assertEqual(strategy[6][1], int(not resets))

    def test_dashboard_matches_live_calls(self):
        lines = [START, poll(0, 10), poll(1, 99), line(2, "wlan0: CTRL-EVENT-DISCONNECTED"),
                 line(6, "heartbeat")]
        rows = list(features(buckets([(lines, 2026)], "hilog")))
        for name in ("hilog", "fused", "framework"):
            model = Predictor(name)
            start = rows[0][0]
            result = replay(model, rows, start, start + 7)
            live = list(model.output(raw(lines)))
            for t, row in live[:2]:
                self.assertAlmostEqual(float(row[1]), result[t-start][0], places=5)
                self.assertEqual(row[0] == "差", result[t-start][1])
            self.assertEqual(result[2], [None, 1, None, None, None])
            self.assertIsNone(result[3])
            self.assertIsNone(result[6])

    def test_relative_scores_only_see_previous_sixty_values(self):
        history = RelativeRisk()
        for t in range(60):
            history.update(t, np.array([0.1, 0.8]))
        np.testing.assert_array_equal(history.update(60, np.array([0.2, 0.2])), [1, 0])
        np.testing.assert_array_equal(history.update(62, np.array([0.2, 0.2])), [0.2, 0.2])


if __name__ == "__main__":
    unittest.main()
