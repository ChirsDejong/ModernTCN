"""No WiFi app statistics, kernel records, or labels are required by FastRx."""
import unittest

from wifi_qoe.fast_rx import FastRx


class FastRxTest(unittest.TestCase):
    def test_xt2_first_evidence_from_main_polls_alone(self):
        # Ordered receive deltas at 22:52:11.179 through 22:52:15.247 (hilog.619).
        rows = [(546538, 376, 1.011), (186362, 150, 1.007), (103367, 127, 1.021),
                (108497, 89, 1.027), (86823, 63, 1.013)]
        rx = FastRx()
        out = [rx.update(t, b / dt, n / dt, True) for t, (b, n, dt) in enumerate(rows, 11)]
        self.assertEqual(out, [(None, 0)] * 4 + [(None, 1)])
        self.assertEqual(rx.update(16, 103230 / 1.017, 72 / 1.017, True, 1), (0, 1))

    def test_focus_and_link_histories_are_independent(self):
        rx = FastRx()
        rx.update(0, 400000, 300, True, 1)
        rx.update(1, 100000, 90, True, 0)
        rx.update(2, 100000, 90, True, 1)
        self.assertEqual(rx.update(3, 100000, 90, True, 1), (0, 1))
        self.assertEqual(rx.update(4, 100000, 90, True, 0), (None, 1))

    def test_last_poll_wins_and_misses_break_consecutive_observations(self):
        rx = FastRx()
        rx.update(0, 400000, 300, True, 1)
        for _ in range(4):
            self.assertEqual(rx.update(1, 100000, 90, True, 1), (0, 0))
        rx.update(2, 100000, 90, True, 1)
        self.assertEqual(rx.update(3, 100000, 90, True, 1), (1, 1))
        self.assertEqual(rx.update(3, 200, 2, True, 1), (0, 0))
        self.assertEqual(rx.update(4, None, None, False, 1), (None, None))
        self.assertEqual(rx.update(5, 100000, 90, True, 1), (0, 0))
        for t in (7, 8, 9):
            self.assertEqual(rx.update(t, 100000, 90, True, 1), (0, 0))

    def test_idle_or_small_packets_do_not_count_as_paced_download(self):
        rx = FastRx()
        rx.update(0, 400000, 300, True, 1)
        for t, rate in enumerate((0, 0, 0, 65000, 65000, 65000), 1):
            self.assertEqual(rx.update(t, rate, 100 if rate else 0, True, 1), (0, 0))


if __name__ == "__main__":
    unittest.main()
