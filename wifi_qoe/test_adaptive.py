"""Causality and activity controls for the optional hilog decision layer."""
import csv
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from wifi_qoe import __main__ as cli, hdc, live_stream, log_paths
from wifi_qoe.adaptive import History, output, read_activity, thresholds
from wifi_qoe.predict import Predictor
from wifi_qoe.stream import seconds
from wifi_qoe.test_label_signals import line, poll
from wifi_qoe.test_live import decisions
from wifi_qoe.test_qoe import raw


def screen(t, state, ms=25):
    return line(t, f"StaInterface: Enter OnScreenStateChanged, screenState={state}.").replace(
        b".125 ", f".{ms:03} ".encode())


class AdaptiveTest(unittest.TestCase):
    def test_cold_start_and_small_background_packets(self):
        torch.set_num_threads(1)
        model = Predictor()
        lines = [poll(i, min(i, 18)*1200, min(i, 18)) for i in range(23)]
        rows = list(live_stream.frames(live_stream.features(raw(lines)), model, history=History(), adaptive=True))
        self.assertEqual([r["state"] for r in rows[:2]], ["warming", "warming"])
        self.assertEqual([d[0] for _, d in output(model, raw(lines))][:2], ["未知", "未知"])
        self.assertNotEqual(rows[2]["state"], "warming")
        self.assertTrue(rows[-1]["adaptive_ready"])
        self.assertEqual(rows[-1]["threshold"], .60)
        self.assertLess(rows[-1]["future_threshold"], .52)
        # Two small packets after a quiet period must not raise the current threshold either.
        lines = [poll(i, max(0, i-18)*120, max(0, i-18)) for i in range(21)]
        rows = list(live_stream.frames(live_stream.features(raw(lines)), model, history=History(), adaptive=True))
        self.assertEqual(rows[-1]["threshold"], .60)
        self.assertGreater(rows[-1]["future_threshold"], .52)

    def test_low_receive_hold_requires_traffic_and_a_recent_alarm(self):
        model = Mock(config={"window": 15}, thresholds=np.array([.60, .52]))

        def run(event=None):
            lines = []
            for t in range(13):
                if t == 6 and event == "missed":
                    lines.append(line(t, "heartbeat"))
                    continue
                size = 50000 if event == "recovery" and t >= 6 else 0
                sent = 0 if event == "idle" else t
                if event == "rollback" and t >= 6:
                    sent -= 6
                lines.append(poll(t, size, size//1000).replace(b"txPackets:2,", f"txPackets:{sent},".encode()))
                if event == "reconnect" and t == 6:
                    lines += [line(t, "wlan0: CTRL-EVENT-DISCONNECTED"),
                              line(t, "wlan0: CTRL-EVENT-CONNECTED")]
                if event == "change" and t == 6:
                    lines.append(line(t, "wlan0: State: changed"))
            scores = [np.array([.8 if t == 4 else .2, .1]) for t in range(13)]
            model.score.side_effect = scores
            rows = list(live_stream.frames(live_stream.features(raw(lines)), model, history=History(), adaptive=True))
            model.score.side_effect = scores
            replay = [d for _, d in output(model, raw(lines))]
            self.assertEqual([r["state"] == "bad" for r in rows], [d[0] == "差" for d in replay])
            self.assertEqual([r["held"] for r in rows], [d[4] == "持续低收包" for d in replay])
            return [i for i, r in enumerate(rows) if r["state"] == "bad"]

        self.assertEqual(run(), list(range(4, 11)))
        self.assertEqual(run("missed"), list(range(4, 11)))
        self.assertEqual(run("idle"), [4])
        for event in ("recovery", "rollback", "reconnect", "change"):
            with self.subTest(event=event):
                self.assertEqual(run(event), [4, 5])

    def test_live_threshold_status_and_decisions_match_replay(self):
        torch.set_num_threads(1)
        model = Predictor()
        lines = [poll(i, min(i, 18)*20000, min(i, 18)*13) for i in range(32)]
        lines += [line(32, "heartbeat"), line(33, "wlan0: CTRL-EVENT-DISCONNECTED"),
                  poll(34, 370000, 240), poll(45, 380000, 250)]
        rows = list(live_stream.frames(live_stream.features(raw(lines)), model, history=History(), adaptive=True))
        for row, (_, expected) in zip(rows, output(model, raw(lines)), strict=True):
            if row["state"] == "down":
                self.assertFalse(expected[1])
                continue
            self.assertEqual((row["threshold"], row["future_threshold"]), tuple(map(float, expected[6:])))
            self.assertEqual((row["state"] == "bad", row["forecast"]), (expected[0] == "差", expected[2] == "差"))
        self.assertFalse(rows[10]["adaptive_ready"])
        self.assertTrue(rows[16]["adaptive_ready"])  # Stable traffic can leave both thresholds unchanged.
        self.assertEqual(rows[16]["threshold"], 0.60)
        self.assertTrue(rows[28]["score"] < 0.60 and rows[28]["future"] < 0.52)
        self.assertFalse(rows[28]["fixed_bad"] or rows[28]["fixed_forecast"])
        self.assertEqual((rows[28]["state"], rows[28]["forecast"]), ("bad", True))
        for row in (rows[32], rows[34], rows[-1]):
            self.assertFalse(row["adaptive_ready"])
            self.assertEqual((row["threshold"], row["future_threshold"]), (0.60, 0.52))

    def test_default_uses_checkpoint_thresholds_without_alarm_extension(self):
        model = Mock(config={"window": 15}, thresholds=np.array([.63, .55]))
        lines = [poll(t, min(t, 18)*20000, min(t, 18)*13)
                 .replace(b"txPackets:2,", f"txPackets:{t},".encode()) for t in range(26)]
        # After a sharp drop, a score at the cutoff should fire once, then clear immediately.
        model.score.side_effect = [np.array([.63, .55]) if t == 22 else np.array([.62, .54])
                                   for t in range(26)]
        with patch.object(History, "cuts", side_effect=AssertionError("unexpected calibration")):
            rows = list(live_stream.frames(live_stream.features(raw(lines)), model))
        self.assertEqual([r["state"] for r in rows[:2]], ["warming", "warming"])
        self.assertEqual({(r["threshold"], r["future_threshold"]) for r in rows}, {(.63, .55)})
        self.assertEqual([i for i, r in enumerate(rows) if r["state"] == "bad"], [22])
        self.assertEqual([i for i, r in enumerate(rows) if r["forecast"]], [22])
        self.assertFalse(any(r["held"] for r in rows))

    def test_phone_reconnect_preserves_fixed_thresholds(self):
        torch.set_num_threads(1)
        model = Predictor()
        lines = [poll(i, min(i, 18)*20000, min(i, 18)*13) for i in range(22)]
        for events in (["wlan0: CTRL-EVENT-DISCONNECTED", "wlan0: CTRL-EVENT-CONNECTED"],
                       [f"OnConnectChangedCallBack status:{s}, code=0, bssid=ab, instId=0" for s in (2, 1)]):
            rows = []
            source = lines + [line(22, e) for e in events] + [poll(i, 360000, 234) for i in (22, 23)]
            live_stream.phone_frames(filter(hdc.relevant, source), 2026, model, threading.Event(), rows.append, Mock())
            self.assertTrue(all((r["threshold"], r["future_threshold"]) == (.60, .52) for r in rows))
            self.assertEqual([row["time"][-2:] for row in rows[-3:]], ["22", "23", "23"])
            self.assertTrue(rows[-2]["provisional"])
            final = [r for r in rows if not r.get("provisional")]
            demo = live_stream.features(raw(source))
            self.assertEqual(decisions(final), decisions(live_stream.frames(demo, model)))
            # Explicit historical comparisons still reset their calibration at reconnect.
            legacy = list(output(model, raw(source)))
            self.assertEqual(float(legacy[-3][1][6]), .45)
            self.assertEqual(float(legacy[-1][1][6]), .60)

    def test_secondary_callback_does_not_reset_or_change_scores(self):
        torch.set_num_threads(1)
        model = Predictor()
        lines = [poll(i, min(i, 18)*20000, min(i, 18)*13) for i in range(23)]
        baseline = list(output(model, raw(lines)))
        for iface, ap in ((0, "ab"), (1, "cd")):
            events = [line(22, f"OnConnectChangedCallBack status:{s}, code=0, bssid={ap}, instId={iface}")
                      for s in (2, 1)]
            source = lines[:-1] + events + lines[-1:]
            rows = []
            live_stream.phone_frames(iter(source), 2026, model, threading.Event(), rows.append, Mock())
            self.assertEqual(rows[-1]["score"], float(baseline[-1][1][1]))
            self.assertEqual(rows[-1]["threshold"], .60)
            self.assertEqual(float(list(output(model, raw(source)))[-1][1][6]), .60 if iface == 0 else .45)

    def test_preview_uses_only_first_fresh_delta_and_preserves_closed_frames(self):
        torch.set_num_threads(1)
        model = Predictor()
        lines = [poll(0, 0, 0), poll(1, 100, 1), poll(1, 200, 2).replace(b".125", b".475"),
                 poll(2, 300, 3, iface="wlan1"), poll(3, 400, 4), poll(4, 20, 1),
                 poll(5, 100, 3, freq=2412), poll(6, 200, 5, freq=2412)]
        rows = []
        live_stream.phone_frames(iter(lines), 2026, model, threading.Event(), rows.append, Mock())
        self.assertEqual([r["time"][-2:] for r in rows if r.get("provisional")], ["01", "06"])
        self.assertEqual(decisions(r for r in rows if not r.get("provisional")),
                         decisions(live_stream.frames(live_stream.features(raw(lines)), model)))

    def test_demo_uses_fixed_thresholds_after_pre_roll(self):
        torch.set_num_threads(1)
        stop, rows = threading.Event(), []
        # Release the pre-roll and first two seconds through the actual device filter.
        with patch.object(stop, "wait", side_effect=lambda delay: delay > 2):
            live_stream.demo(log_paths.DEMO, Predictor(), stop, Mock(), rows.append, Mock(), Mock())
        self.assertEqual(rows[0]["time"][-8:], "15:52:14")
        self.assertTrue(all((r["threshold"], r["future_threshold"]) == (.60, .52) for r in rows))

    def test_recent_change_missing_samples_and_resets(self):
        h = History()
        base = np.array([0.60, 0.52])
        steady = (500000, 400, 0, 35, None, -55)
        drop = (0, 0, 0, 35, None, -55)
        for t in range(65):
            np.testing.assert_allclose(thresholds(base, h.update(t, steady)), base)
        h.update(65, drop)
        np.testing.assert_allclose(thresholds(base, h.update(66, drop)), [0.45, 0.42])
        self.assertEqual(h.update(67, (None, None, 0, 35, None, -55)), (0, 0, 0))
        for t, info, down in [(69, steady, False), (90, steady, True), (111, None, False)]:
            self.assertEqual(h.update(t, info, down), (0, 0, 0))
            self.assertEqual(h.update(t+1, drop), (0, 0, 0))
            for s in range(t+2, t+21):
                h.update(s, steady)
        np.testing.assert_allclose(thresholds(base, (-1, -1, -1)), [0.90, 0.72])

    def test_actions_do_not_change_the_past_or_leak_an_idle_window(self):
        torch.set_num_threads(1)
        model = Predictor()
        start = int(seconds("2026-11-19 20:02:00"))
        lines = [poll(i, min(i, 18)*600000, min(i, 18)*400) for i in range(32)]
        events = [(start+18, "pause"), (start+20, "screen_off"),
                  (start+22, "screen_on"), (start+25, "play")]
        normal = list(model.output(raw(lines)))
        adaptive = list(output(model, raw(lines)))
        self.assertEqual([r[1:4:2] for _, r in normal], [r[1:4:2] for _, r in adaptive])
        gated = list(output(model, raw(lines), events=events))
        self.assertEqual(gated[:18], adaptive[:18])
        self.assertTrue(all(r[0] == r[2] == "不评估" for _, r in gated[18:25]))
        self.assertEqual([r[4] for _, r in gated[25:27]], ["恢复采样"]*2)
        self.assertEqual(gated[27:], list(output(model, raw(lines[25:])))[2:])
        self.assertEqual(gated[27][1][6:], ("0.600000", "0.520000"))

    def test_wake_across_gap_and_explicit_disconnect(self):
        model = Predictor()
        t = int(seconds("2026-11-19 20:02:00"))
        lines = [poll(0, 0, 0), poll(1, 10, 1), line(2, "wlan0: CTRL-EVENT-DISCONNECTED"),
                 poll(25, 20, 2), poll(26, 30, 3), poll(27, 40, 4)]
        events = [(t+1, "screen_off"), (t+20, "screen_on")]
        result = dict(output(model, raw(lines), events=events))
        self.assertEqual(result[t+1][4], "灭屏")
        self.assertEqual(result[t+2][4], "已断开")
        self.assertEqual(result[t+25][4], "恢复采样")
        self.assertTrue(result[t+27][1])

    def test_reject_buffering_as_user_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "activity.csv"
            path.write_text("time,event\n2026-11-19 20:02:00,buffering\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "未知操作"):
                read_activity(path)

    def test_screen_source_and_values_are_strict(self):
        valid = [screen(0, 1),
                 line(1, "ScanInterface: Enter ScanInterface::OnScreenStateChanged, screenState=2."),
                 line(2, "StaStateMachine: [abc]DealScreenStateChangedEvent, Receive msg: screenState=1"),
                 line(3, "StaStateMachine: ClosedState::DealScreenStateChangedEvent, Receive msg: screenState=2"),
                 line(4, "ScanService: Screen state(1:OPEN, 2:CLOSE): 1.")]
        invalid = [screen(5, -1), screen(6, 20), screen(7, 2).replace(b"StaInterface", b"Other"),
                   line(8, "ScanService: Screen state(1:OPEN, 2:CLOSE): -1."),
                   line(9, "StaStateMachine: DealScreenStateChangedEvent, Receive msg: screenState=2 other"),
                   line(10, "OnForegroundApplicationChanged bundleName: App1, isFocused: 0")]
        rows = [b.get("screen") for _, b in raw(valid + invalid)]
        self.assertEqual(rows[:5], [[(25, "screen_on")], [(125, "screen_off")], [(125, "screen_on")],
                                    [(125, "screen_off")], [(125, "screen_on")]])
        self.assertEqual(rows[5:], [None] * len(invalid))

    def test_screen_order_duplicates_and_same_second_wake(self):
        model = Predictor()
        polls = [poll(i, i * 10000, i * 8) for i in range(14)]
        lines = polls[:5] + [screen(5, 2), *polls[5:8], screen(8, 1), polls[8], screen(8, 1, 150),
                             screen(9, 1), *polls[9:11], screen(11, 1, 90), screen(11, 2, 5), *polls[11:]]
        baseline = list(output(model, raw(polls)))
        self.assertEqual(list(output(model, raw(lines))), baseline)
        bright = polls[:5] + [screen(5, 1), polls[5], screen(6, 1), *polls[6:]]
        self.assertEqual(list(output(model, raw(bright), screen_events=True)), baseline)
        result = list(output(model, raw(lines), screen_events=True))
        self.assertEqual(result[:5], baseline[:5])
        self.assertTrue(all(r[0] == r[2] == "不评估" and r[4] == "灭屏" for _, r in result[5:8]))
        for wake in (8, 11):
            self.assertEqual([r[4] for _, r in result[wake:wake+2]], ["恢复采样"] * 2)
            self.assertEqual(result[wake+2], list(output(model, raw(polls[wake:])))[2])

    def test_disconnect_survives_screen_boundaries_and_gap_forgets_screen(self):
        lines = [poll(0, 0, 0), line(1, "wlan0: CTRL-EVENT-DISCONNECTED"), screen(2, 2), screen(3, 1),
                 screen(4, 2), line(4, "wlan0: CTRL-EVENT-CONNECTED"), poll(8, 0, 0), poll(9, 1, 1),
                 poll(10, 2, 2)]
        result = [r for _, r in output(Predictor(), raw(lines), screen_events=True)]
        self.assertEqual([r[4] for r in result[1:5]], ["已断开"] * 3 + ["灭屏"])
        self.assertEqual(result[5][4], "起始采样")
        self.assertTrue(result[-1][1])

    def test_poll_before_wake_in_the_same_second_is_excluded(self):
        lines = [screen(0, 2), poll(0, 100, 1), poll(1, 200, 2), screen(1, 1, 800),
                 poll(2, 300, 3), poll(3, 400, 4), poll(4, 500, 5)]
        model = Predictor()
        result = list(output(model, raw(lines), screen_events=True))
        self.assertEqual(result[1][1][4], "数据不足")
        self.assertEqual([r[4] for _, r in result[2:4]], ["恢复采样"] * 2)
        self.assertEqual(result[4], list(output(model, raw(lines[-3:])))[-1])

    def test_simulated_foreground_idle_uses_screen_evidence_only(self):
        # Controlled video foreground example in ADAPTIVE.md, not a labelled capture.
        lines = []
        for i in range(45):
            if i in (18, 38):
                lines.append(screen(i, 2 if i == 18 else 1))
            n = min(i, 17) + max(0, i - 37)
            lines.append(poll(i, n * 600000, n * 400))
        model = Predictor()
        baseline = [r for _, r in output(model, raw(lines))]
        gated = [r for _, r in output(model, raw(lines), screen_events=True)]
        self.assertEqual(gated[:18], baseline[:18])
        self.assertEqual([sum(r[j] == "差" for r in baseline[18:38]) for j in (0, 2)], [5, 7])
        self.assertTrue(all(r[0] == r[2] == "不评估" for r in gated[18:38]))
        self.assertEqual([r[4] for r in gated[38:40]], ["恢复采样"] * 2)
        self.assertTrue(gated[40][1])

    def test_screen_cli_uses_same_rules_for_stdin_and_file(self):
        data = b"".join([poll(0, 0, 0), screen(1, 2), poll(1, 1, 1)])
        args = ["wifi_qoe", "--adaptive", "--screen-events", "--year", "2026", "--input"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hilog.txt"
            path.write_bytes(data)
            for source in ("-", str(path)):
                with patch("sys.argv", [*args, source]), patch("sys.stdin", buffer=io.BytesIO(data)), \
                        patch("sys.stdout", new_callable=io.StringIO) as out:
                    self.assertEqual(cli.main(), 0)
                    self.assertEqual(list(csv.reader(out.getvalue().splitlines()))[-1][5], "灭屏")
            for flags in ([], ["--adaptive", "--activity", "file.csv"]):
                with patch("sys.argv", ["wifi_qoe", "--input", str(path), "--screen-events", *flags]), \
                        patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                    cli.main()
