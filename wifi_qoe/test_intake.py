"""End-to-end tests for a new capture, with and without a reviewed reference."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from wifi_qoe.annotation_store import Store
from wifi_qoe.intake import MODELS, run
from wifi_qoe.test_qoe import START, line, poll


class IntakeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.device = self.root / "LOG_2026_1119_200210"
        self.log = self.device / "hilog" / "hilog.001.20261119-200210.txt"
        self.log.parent.mkdir(parents=True)
        self.out = self.root / "output"
        self.source = START + b"".join(poll(i, i*50) for i in range(6))
        self.source += line(5, "networkQoeChanged:level=5,channel=2")
        self.source += line(5, "WifiProService: WIFIPRO_QOE_SLOW received")
        self.source += line(5, "WifiProStateMachine: wifi to wifi, app qoe slow").replace(b".250", b".351")
        self.log.write_bytes(self.source)

    def export(self, reviewed, ranges):
        store = Store(self.device, self.root / "labels", single=True)
        name, meta = next(iter(store.meta.items()))
        start = meta["lo"] - 250  # First line occurs at .250.
        draft = dict(revision=0, reviewed=reviewed,
                     ranges=[dict(start=start+a, end=start+b) for a, b in ranges])
        return Path(store.save(name, draft, export=True)["path"])

    def rows(self):
        with (self.out / "seconds.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_unlabelled_capture_preserves_input_and_matches_dashboard(self):
        result = run(self.device, self.out)
        self.assertEqual(self.log.read_bytes(), self.source)
        self.assertEqual(result, json.loads((self.out / "summary.json").read_text(encoding="utf-8")))
        self.assertEqual(result["profile"], "field_trial_v2")
        self.assertEqual(result["labelled_seconds"], 0)
        self.assertEqual([r["modern_tcn_reason"] for r in self.rows()[:3]], ["warming", "warming", "model"])
        for r in self.rows()[:2]:
            self.assertEqual(r["modern_tcn_stalled"], "")
            self.assertNotEqual(r["hist_gbdt_stalled"], "")
        page = (self.out / "replay.html").read_text(encoding="utf-8")
        panels, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
        self.assertEqual(panels[0]["truth"], [-1]*6)
        self.assertEqual(panels[0]["slow_events"], {"5": {"QOE_SLOW": 250, "APP_SLOW": 351}})
        row = self.rows()[-1]
        self.assertEqual((row["qoe_received_ms"], row["app_slow_ms"]), ("250", "351"))
        self.assertEqual((row["truth"], row["qoeLevel"], row["qoe_slow"]), ("", "5", "1"))
        for model in MODELS:
            self.assertIsNone(result["models"][model]["fp"])
            bad, cut, reason = panels[0]["field_trial"][-1][model]
            self.assertEqual(row[model+"_stalled"], str(int(bad)))
            self.assertEqual(row[model+"_reason"], reason)
            self.assertEqual(float(row[model+"_threshold"]), cut)
            self.assertTrue(0 <= float(row[model+"_score"]) <= 1)

    def test_partial_labels_only_count_positive_seconds(self):
        csv_path = self.export(False, [(1750, 3000)])
        result = run(self.log.parent, self.out, labels=csv_path)
        self.assertEqual([r["truth"] for r in self.rows()], ["", "1", "1", "", "", ""])
        for name, m in result["models"].items():
            self.assertEqual(m["tp"] + m["fn"], 1 if name == "modern_tcn" else 2)
            self.assertEqual(m["covered_events"], 1)
            self.assertIsNone(m["false_positive_rate"])
        result = run(self.log, self.out, labels=csv_path,
                     window_start="2026-11-19 20:02:01", window_end="2026-11-19 20:02:05")
        self.assertEqual(result["labelled_seconds"], 4)

    def test_reviewed_normal_only_counts_complete_observed_seconds(self):
        self.log.write_bytes(self.source.replace(poll(2, 100), b""))
        result = run(self.log, self.out, labels=self.export(True, []))
        self.assertEqual([r["truth"] for r in self.rows()], ["", "0", "", "0", "0", ""])
        self.assertEqual(result["events"], 0)
        for name, m in result["models"].items():
            self.assertIsNone(m["recall"])
            if name == "modern_tcn":
                # Both short spans are still warming up during the reviewed seconds.
                self.assertIsNone(m["fp"])
                self.assertIsNone(m["tn"])
            else:
                self.assertEqual(m["tn"] + m["fp"], 3)

    def test_disconnected_seconds_are_unscored_and_window_can_span_gap(self):
        with self.log.open("ab") as f:
            f.write(line(6, "OnConnectChangedCallBack status:2, code=0, bssid=ab, instId=0"))
            f.write(START.replace(b":00.", b":14.") + poll(14, 0) + poll(15, 200))
        result = run(self.device, self.out, labels=self.export(True, []))
        rows = self.rows()
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows[6]["state"], "down")
        self.assertEqual(rows[7]["time"], "2026-11-19 20:02:14")
        for model, m in result["models"].items():
            self.assertEqual(rows[6][model+"_stalled"], "")
            self.assertEqual(m["scored_seconds"], 4 if model == "modern_tcn" else 8)
            self.assertEqual(m["tn"] + m["fp"], 4 if model == "modern_tcn" else 6)

    def test_warming_only_event_is_not_a_miss(self):
        result = run(self.device, self.out, labels=self.export(False, [(1000, 2000)]))
        modern = result["models"]["modern_tcn"]
        self.assertIsNone(modern["fn"])
        self.assertEqual(modern["covered_events"], 0)
        self.assertEqual(result["models"]["catboost"]["covered_events"], 1)

    def test_event_cannot_span_gaps(self):
        with self.log.open("ab") as f:
            f.write(START.replace(b":00.", b":14.") + poll(14, 0) + poll(15, 200))
        csv_path = self.export(True, [(4000, 15000)])
        with self.assertRaisesRegex(ValueError, "断档"):
            run(self.device, self.out, labels=csv_path)
        self.assertFalse(self.out.exists())

    def test_prevent_overwriting_label_file(self):
        self.out.mkdir()
        csv_path = self.export(False, [(1000, 2000)]).rename(self.out / "seconds.csv")
        original = csv_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "同名"):
            run(self.device, self.out, labels=csv_path)
        self.assertEqual(csv_path.read_bytes(), original)

    def test_year_and_invalid_inputs(self):
        file = self.root / "log.txt"
        file.write_bytes(self.source)
        with self.assertRaisesRegex(ValueError, "--year"):
            run(file, self.out)
        result = run(file, self.out, year=2026, labels=self.export(True, [(2000, 3000)]))
        self.assertEqual(result["labelled_seconds"], 4)
        self.assertEqual(result["events"], 1)
        original = self.rows()
        with self.assertRaisesRegex(ValueError, "配对"):
            run(file, self.out, window_start="2026-11-19 20:02:00")
        file.write_bytes(line(1, "no usable polls"))
        with self.assertRaisesRegex(ValueError, "SignalPoll"):
            run(file, self.out, year=2026)
        self.assertEqual(original, self.rows())


if __name__ == "__main__":
    unittest.main()
