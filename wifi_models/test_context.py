"""Check the current-only objective and the optional causal context fields."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from wifi_qoe.model import COMPACT
from wifi_qoe.test_label_signals import line, poll
from wifi_qoe.test_qoe import raw
from .context import FIELDS, context_rows
from .dataset import load
from .evaluate import trial
from .modern_tcn import build
from .train import experiment, predict_windows, thresholds


def observations(lines):
    fields = FIELDS["combined"]
    return [dict(zip(fields, x)) if x is not None else None
            for _, x, _ in context_rows(raw(lines), fields)]


class ContextTest(unittest.TestCase):
    def test_qoe_last_wifi_report_only_and_no_forward_fill(self):
        lines = [poll(0, 0, 0), line(0, "networkQoeChanged:level=4,channel=2"),
                 line(0, "networkQoeChanged:level=5,channel=2").replace(b".125", b".850"),
                 poll(1, 200, 1), line(1, "networkQoeChanged:level=5,channel=1"),
                 poll(2, 400, 2), line(2, "networkQoeChanged:level=4,channel=2"),
                 line(3, "wlan0: CTRL-EVENT-DISCONNECTED"), line(3, "networkQoeChanged:level=5,channel=2")]
        rows = list(context_rows(raw(lines), FIELDS["qoe"]))
        self.assertEqual([tuple(x[-2:]) for _, x, _ in rows], [(1, 1), (0, 0), (0, 1), (0, 0)])
        self.assertEqual(FIELDS["qoe"][:-2], COMPACT)
        for name, removed in (("qoe_swap", "rx_drop"), ("qoe_rtt", "app_rtt")):
            fields = FIELDS[name]
            self.assertEqual(fields[:-2], tuple(k for k in COMPACT if k not in (removed, "has_rtt")))
            self.assertEqual(fields[-2:], FIELDS["qoe"][-2:])

    def test_ap_change_and_disconnect_do_not_cross_history(self):
        def sample(i, name):
            return poll(i, i * 400, i).replace(b"bssid:ab", b"bssid:" + name)

        lines = [sample(0, b"a"), sample(1, b"a").replace(b"rssi:-61", b"rssi:-81"),
                 sample(2, b"b"), line(3, "wlan0: CTRL-EVENT-DISCONNECTED"),
                 line(4, "wlan0: CTRL-EVENT-CONNECTED"), sample(4, b"c"), sample(6, b"d")]
        rows = observations(lines)
        self.assertEqual(rows[:2], observations(lines[:2]))
        self.assertEqual([r["ap_change"] for r in rows], [0, 0, 1, 0, 0, 0])
        self.assertEqual([r["rssi_drop"] for r in rows], [0, 20, 0, 0, 0, 0])
        self.assertEqual([r["link_down"] for r in rows], [0, 0, 0, 1, 0, 0])

    def test_distinguish_idle_transmit_and_missing_counter(self):
        lines = [poll(0, 0, 0), poll(1, 0, 0), poll(2, 0, 0).replace(b"txPackets:2", b"txPackets:3"),
                 line(3, "tick"), line(4, "OnConnectChangedCallBack status:2, code=0, bssid=ab, instId=0"),
                 line(4, "OnConnectChangedCallBack status:1, code=0, bssid=ab, instId=0"), poll(4, 0, 0)]
        rows = observations(lines)
        self.assertEqual([r["quiet"] for r in rows], [0, 1, 0, 0, 0])
        self.assertEqual([r["tx_with_low_rx"] for r in rows], [0, 0, 1, 0, 0])
        self.assertEqual((rows[-1]["link_break"], rows[-1]["link_down"]), (1, 0))

    def test_unknown_ap_is_not_a_roam(self):
        lines = [poll(0, 0, 0), poll(1, 0, 0).replace(b"bssid:ab", b"bssid:00:00:00:00:00:00"),
                 poll(2, 0, 0).replace(b"bssid:ab", b"bssid:cd")]
        self.assertEqual([r["ap_change"] for r in observations(lines)], [0, 0, 0])

    def test_extended_inputs_match_original_windows_and_labels(self):
        base = load(bundled=True)
        extended = load(bundled=True, feature_set="combined")
        for name in ("time", "y", "held", "group", "session"):
            np.testing.assert_array_equal(getattr(base, name), getattr(extended, name))
        np.testing.assert_array_equal(extended.x[:, :, :len(COMPACT)], base.x)

    def test_single_target_has_no_forecast_in_report(self):
        data = load(bundled=True)
        scores = np.linspace(0., 1., len(data.x))[:, None]
        rows = trial(replace(data, y=data.y[:, :1]), scores, "modern_tcn", 8)
        self.assertEqual(rows[-1]["events"], 52)
        for row in rows:
            self.assertNotIn("threshold_3s", row)
            self.assertNotIn("early_auc", row)
            self.assertNotIn("future_auc", row)

    def test_current_only_initialization_and_reload(self):
        torch.manual_seed(8)
        both = build(18, 15).eval()
        torch.manual_seed(8)
        single = build(18, 15, current_only=True).eval()
        x = torch.randn(2, 15, 18)
        torch.testing.assert_close(single(x), both(x)[:, :1])
        data = load(bundled=True, feature_set="link")
        data = replace(data, y=data.y[:, :1])
        with tempfile.TemporaryDirectory() as temp:
            scores = experiment(data, "modern_tcn", 8, 1, "cpu", Path(temp))
            path = Path(temp) / "modern_tcn/8/model.pt"
            with self.assertRaises(ValueError):
                predict_windows(path, data.x[:1], fields=data.fields[::-1])
            results, alarms = predict_windows(path, data.x[data.held], fields=data.fields)
            self.assertEqual(results.shape, (data.held.sum(), 1))
            np.testing.assert_allclose(scores[data.held], results, atol=1e-6)
            np.testing.assert_array_equal(alarms, results >= thresholds(data, scores))
