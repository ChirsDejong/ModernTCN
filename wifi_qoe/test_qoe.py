"""Regression checks for interface selection, causality, playback, and evaluation."""
import io
import json
import tempfile
import unittest
from math import log1p
from pathlib import Path

import numpy as np
import torch

from wifi_qoe.data import cases, targets
from wifi_qoe.model import HERE, window_rows
from wifi_qoe.predict import Predictor
from wifi_qoe.stream import FUSED, buckets, features, recordings, seconds


def line(sec, msg):
    return f"11-19 20:02:{sec:02d}.250 {msg}\n".encode()


def poll(sec, rx, bssid="ab", network=3):
    return line(sec, f"StaStateMachine: SignalPoll,bssid:{bssid},ssid:lab,networkId:{network},"
                f"rssi:-65,noise:-82,chload:500,snr:25,ulDelay:4,txLinkSpeed:100,rxLinkSpeed:200,"
                f"txBytes:40,rxBytes:{rx},txFailed:0,txPackets:2,rxPackets:5")


def tenth(i):
    return (poll(i // 10, i*i*100).replace(b".250", f".{i%10}00".encode())
            .replace(b"rxPackets:5", f"rxPackets:{i}".encode())
            .replace(b"ulDelay:4", f"ulDelay:{i}".encode()))


START = line(0, "OnConnectChangedCallBack status:1, code=0, bssid=ab, instId=0")


def raw(lines, source="hilog"):
    return buckets([(lines, 2026)], source)


def vector(lines):
    return list(features(raw(lines)))[-1][1]


class StreamTest(unittest.TestCase):
    def test_lag_events_are_distinct_from_app_levels_and_model_inputs(self):
        base = [START, poll(0, 100), poll(1, 250)]
        pro = line(1, "WifiProService: [ff 1 1]WIFIPRO_QOE_SLOW received")
        dps = line(1, "WifiNetworkMgrExt: detect qoe slow, notify dps").replace(b".250", b".750")
        for extra, expected in [([pro], (250, 1)), ([dps], (750, 2)), ([dps, pro], (750, 3))]:
            b = list(raw(base + extra))[-1][1]
            self.assertEqual(b["lag"], expected)
            self.assertNotIn("report", b)
            self.assertEqual(vector(base + extra), vector(base))

    def test_100ms_polls_keep_second_rates_and_early_rtt_match(self):
        lines = [START] + [tenth(i) for i in range(29)]
        lines.insert(14, line(1, "AdaBoostPredict# Ada,index:2,rssi:-65,chload:500,uldelay:10,rtt:42"))
        rows = [dict(zip(FUSED, x)) for _, x, _ in features(raw(lines))]
        self.assertEqual([r["has_delta"] for r in rows], [0, 1, 1])
        self.assertAlmostEqual(rows[1]["rx"], log1p((36100 - 8100) / 1.0))
        self.assertAlmostEqual(rows[2]["rx"], log1p((78400 - 36100) / 0.9), places=6)
        self.assertAlmostEqual(rows[2]["rx_pps"], log1p(10), places=6)
        self.assertAlmostEqual(rows[1]["rtt"], log1p(42))

    def test_100ms_polls_cannot_hide_intermediate_counter_reset_or_radio_switch(self):
        for broken in (tenth(15).replace(b"rxBytes:22500", b"rxBytes:0"),
                       tenth(15).replace(b"rssi:", b"freq:2412,rssi:")):
            lines = [START] + [broken if i == 15 else tenth(i) for i in range(30)]
            rows = [x[FUSED.index("has_delta")] for _, x, _ in features(raw(lines))]
            self.assertEqual(rows, [0, 0, 1])

    def test_primary_only_even_when_other_link_is_busier(self):
        lines = [START, line(0, "AfterApLinkedprocess, Receive bssid=cd m_instId = 1"),
                 poll(0, 100), poll(0, 800, "cd", 0), poll(1, 105), poll(1, 30000, "cd", 0),
                 line(1, "wlan1: Event SCAN_STARTED"), line(1, "wlan1: CTRL-EVENT-DISCONNECTED")]
        v = dict(zip(FUSED, vector(lines)))
        self.assertAlmostEqual(v["rx"], log1p(5))
        self.assertEqual(v["has_delta"], 1)
        self.assertEqual(v["scan"] + v["disconnect"], 0)

    def test_mid_capture_requires_evidence_and_counters_match(self):
        self.assertIsNone(vector([poll(0, 250)]))
        ai = line(0, "AIWifiInfo:txRate:100,rxRate:200,txBytes:40,rxBytes:250,txPackets:2,"
                     "rxPackets:5,txPpduRetryCnt:21,ppduPer:0.35")
        self.assertIsNone(vector([poll(0, 256), ai]))
        self.assertEqual(vector([poll(0, 250), ai])[FUSED.index("ppdu")], 0.35)

    def test_reset_does_not_imply_zero_traffic(self):
        v = vector([START, poll(0, 100), poll(1, 90)])
        self.assertEqual(v[FUSED.index("has_delta")], 0)
        v = vector([START, poll(0, 100), poll(1, 100)])
        self.assertEqual(v[FUSED.index("has_delta")], 1)
        self.assertEqual(v[FUSED.index("rx")], 0)

    def test_missing_stale_and_disconnected_are_distinct(self):
        stream = [START, poll(0, 100)] + [line(i, "heartbeat") for i in range(1, 6)]
        self.assertEqual(list(features(raw(stream)))[-1][1:], (None, False))
        stream.append(line(6, "wlan0: CTRL-EVENT-DISCONNECTED"))
        self.assertEqual(list(features(raw(stream)))[-1][1:], (None, True))

    def test_no_future_or_application_label_leakage(self):
        lines = [START, poll(0, 100), poll(1, 110)]
        junk = [line(1, "AVCODEC_JANK_FAULT enterbuffering : 1 GameNetInfo"),
                line(1, "NisPsSlow:1,NProba:999"), poll(2, 99999), poll(1, 1)]
        self.assertEqual(list(features(raw(lines))), list(features(raw(lines + junk)))[:2])
        windows = list(window_rows([(1, [3], False), (3, [4], False)], 3))
        self.assertTrue(np.isnan(windows[-1][1][:-1]).all())

    def test_one_pass_live_and_sorted_rotations_match(self):
        lines = [START, poll(0, 100), poll(1, 180)]
        k = line(1, "<1> [MPXX][vap:2]wal_cfg80211_get_station::rssi[-65] chload[500] noise[-82] snr[25]")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hilog.999.20261119-200200.txt").write_bytes(b"".join(lines[:2]))
            (root / "hilog.000.20261119-200201.txt").write_bytes(lines[2])
            (root / "hilog_kmsg.003.20261119-200201").write_bytes(k)
            replay = list(features(recordings(root, root)))
        live = list(features(raw(io.BytesIO(b"".join(lines) + k), "mixed")))
        self.assertEqual(replay, live)
        self.assertEqual(live[-1][1][FUSED.index("k_station")], 1)


class TrainingTest(unittest.TestCase):
    def test_target_alignment_and_ignore(self):
        now = "2026-11-19 20:02:"
        def row(a, b, tag):
            return dict(start=now+a, end=now+b, confidence=tag, window_start=now+"00", window_end=now+"05")
        rows = [row("03.400", "04", "high"), row("01", "02", "ignore")]
        t = int(seconds(now+"00")) + np.arange(5)
        np.testing.assert_array_equal(targets(t, rows), [0, -1, 0, 1, 0])
        np.testing.assert_array_equal(targets(t+3, rows), [1, 0, -1, -1, -1])

    def test_saved_folds_exclude_test_group_and_december(self):
        main = {r["group"] for rows in cases().values() for r in rows if r["confidence"] == "high"}
        hold = {r["group"] for rows in cases("holdout.csv").values() for r in rows}
        self.assertTrue(main.isdisjoint(hold))
        for mode in ("hilog", "fused", "framework"):
            folds = json.loads((HERE / "results" / f"{mode}.json").read_text())["folds"]
            for group in main:
                self.assertEqual(set(folds[group]["train"]), main - {group})
                self.assertLessEqual(max(folds[group]["chosen"]["validation_fpr"]), 0.10)
            self.assertEqual(set(folds["refit"]["train"]), main)

    def test_all_weights_and_streaming_outputs(self):
        torch.set_num_threads(1)
        lines = [START, poll(0, 1), poll(1, 55), line(2, "wlan0: CTRL-EVENT-DISCONNECTED")]
        for mode in ("hilog", "fused", "framework"):
            model = Predictor(mode)
            out = list(model.output(raw(lines)))
            self.assertEqual(len(out), 3)
            self.assertTrue(0 <= float(out[1][1][1]) <= 1)
            self.assertEqual(out[2][1][:5], ("差", "", "未知", "", "已断开"))
            self.assertEqual(out[:2], list(model.output(raw(lines[:3]))))


if __name__ == "__main__":
    unittest.main()
