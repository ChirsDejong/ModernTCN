"""Check AP loss detection with no connection event or application labels."""
import unittest
from math import log1p

import numpy as np
import torch

from .live_stream import frames
from .field_trial import decision, has_packets, low_return
from .model import COMPACT, HERE, window_rows
from .outage import outage_hint
from .predict import Predictor
from .stream import FUSED


class OutageTest(unittest.TestCase):
    def test_field_trial_only_uses_corroborated_levels_for_trees(self):
        x = np.zeros((15, len(COMPACT)), dtype=np.float32)
        x[-1, COMPACT.index("tx_pps")] = log1p(2)
        self.assertFalse(has_packets(x, COMPACT))
        self.assertFalse(low_return(x[-1], COMPACT))
        x[-1, COMPACT.index("has_delta")] = 1
        self.assertTrue(has_packets(x, COMPACT))
        self.assertTrue(low_return(x[-1], COMPACT))
        x[-1, COMPACT.index("rx")] = log1p(8192)
        self.assertFalse(low_return(x[-1], COMPACT))
        for name in ("hist_gbdt", "catboost"):
            for grade, low in ((None, True), (4, True), (5, False)):
                self.assertFalse(decision(name, .1, .6, grade, True, False, low)[0])
            self.assertEqual(decision(name, .1, .6, 5, True, False, True)[2], "level")
            self.assertEqual(decision(name, .1, .6, 5, True, True, True)[2], "ap")
            self.assertFalse(decision(name, .9, .6, 5, False, False, False)[0])
        self.assertFalse(decision("modern_tcn", .59, .6, 5, True, True, True)[0])
        self.assertEqual(decision("modern_tcn", .6, .6, 5, False, False, False), (True, .6, "model"))
        self.assertIsNone(decision("modern_tcn", .9, .6, 5, True, True, True, warming=True)[0])
        self.assertTrue(decision("modern_tcn", .70, .6, None, True, False, False)[0])
        self.assertTrue(decision("hist_gbdt", .50, .6, None, True, False, False)[0])
        self.assertFalse(decision("catboost", .50, .6, None, True, False, False)[0])
        with self.assertRaises(ValueError):
            decision("catboost", .50, .6, 3, True, False, False)

    def test_requires_activity_and_recent_valid_counters(self):
        x = np.zeros((15, len(COMPACT)), dtype=np.float32)
        x[:, COMPACT.index("has_delta")] = 1
        self.assertFalse(outage_hint(x, COMPACT))
        x[-1, COMPACT.index("tx_pps")] = log1p(30)
        self.assertFalse(outage_hint(x, COMPACT))  # A single upload burst.
        x[-2, COMPACT.index("tx_pps")] = log1p(5)
        self.assertTrue(outage_hint(x, COMPACT))
        self.assertFalse(outage_hint(x[-5:], COMPACT))
        for key, value in (("disconnect", 1), ("wpa", 1), ("has_delta", 0),
                           ("rx", log1p(2048)), ("rx_pps", log1p(20))):
            with self.subTest(key=key):
                broken = x.copy()
                broken[-3, COMPACT.index(key)] = value
                self.assertFalse(outage_hint(broken, COMPACT))
        for i in (-3, -1):
            x[i, COMPACT.index("has_delta")] = 0
            x[i, COMPACT.index("poll_age")] = 1
            self.assertEqual(outage_hint(x, COMPACT), i == -3)

    def test_download_history_cannot_cross_a_reset_or_hide_recovery(self):
        x = np.zeros((15, len(COMPACT)), dtype=np.float32)
        x[:, COMPACT.index("has_delta")] = 1
        x[-10:-8, COMPACT.index("rx")] = log1p(1024*1024)
        x[-4:-2, COMPACT.index("tx_pps")] = log1p(1)
        self.assertTrue(outage_hint(x, COMPACT))
        for key, value in (("wpa", 1), ("disconnect", 1), ("has_delta", 0)):
            reset = x.copy()
            reset[-7, COMPACT.index(key)] = value
            self.assertFalse(outage_hint(reset, COMPACT))
        x[-1, COMPACT.index("rx")] = log1p(64000)
        self.assertFalse(outage_hint(x, COMPACT))

    def test_real_capture_keeps_scores_and_matches_compact_inference(self):
        torch.set_num_threads(1)
        with np.load(HERE / "results/ap_1221.npz") as f:
            self.assertEqual(tuple(f["fields"]), FUSED)
            rows = [(int(t), v if np.isfinite(v[0]) else None, bool(d))
                    for t, v, d in zip(f["t"], f["x"], f["down"], strict=True)]
        live = list(frames(rows, Predictor()))
        compact = [FUSED.index(k) for k in COMPACT]
        for row, (_, x, _) in zip(live, window_rows(rows, 15), strict=True):
            expected = "12:02:33" <= row["time"][11:] < "12:03:02"
            self.assertEqual(row.get("outage_hint", False), expected)
            if x is not None:
                self.assertEqual(outage_hint(x[:, compact], COMPACT), expected)
            if expected:
                for decision in row["trees"].values():
                    self.assertLess(decision["score"], decision["threshold"])
                    self.assertFalse(decision["bad"])
