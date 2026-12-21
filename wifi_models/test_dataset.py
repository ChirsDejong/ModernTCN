import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from wifi_models.dataset import load
from wifi_models.modern_tcn import frozen_scores
from wifi_qoe import labels, log_paths
from wifi_qoe.model import HERE, window_rows
from wifi_qoe.predict import Predictor
from wifi_qoe.stream import FUSED, HILOG, features, recordings, wall
from wifi_qoe.test_label_signals import poll


class BundledDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(bundled=True)

    def test_all_seconds_and_both_labels_match_archive(self):
        d = self.data
        self.assertEqual(d.x.shape, (5007, 15, 15))
        self.assertEqual(d.y.shape, (5007, 2))
        self.assertEqual(d.x.dtype, np.float32)
        self.assertEqual(set(d.group[~d.held]), {"ecnu", "fudan", "sjtu", "taobao"})
        self.assertEqual(set(d.group[d.held]), {"dec_video"})
        self.assertEqual(set(d.events), set(d.session[d.held]))
        expected = {}
        for filename, level in (("hilog.csv", "high"), ("dec_hilog.csv", "holdout")):
            with (HERE / "results" / filename).open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if row["level"] == level:
                        expected[row["session"], row["second"]] = (
                            row["group"], level == "holdout", int(row["target"]), int(row["target_3s"] or -1))
        self.assertEqual(len(expected), 5007)
        for name, t, group, test, y in zip(d.session, d.time, d.group, d.held, d.y, strict=True):
            key = name, wall(t)
            self.assertEqual((group, test, *y), expected.pop(key), key)
        self.assertFalse(expected)

    def test_original_feature_order_and_cold_start(self):
        d = self.data
        manifest = json.loads((Path(__file__).parent / "results/current/manifest.json").read_text(encoding="utf-8"))
        columns = [HILOG.index(k) for k in manifest["fields"]]
        self.assertEqual(np.isnan(d.x).any(axis=(1, 2)).sum(), 7)
        self.assertTrue(np.isfinite(d.x[:, -1]).all())
        for table in ("cases.csv", "holdout.csv"):
            for name, rows in labels.read_sessions(HERE / table).items():
                mask = d.session == name
                if not mask.any():
                    continue
                path, = log_paths.matching_devices(log_paths.DEMO, rows[0]["path"])
                # The original pipeline selects fields after building the full history.
                windows = {t: x for t, x, _ in window_rows(features(recordings(path)), 15)}
                expected = np.stack([windows[t][:, columns] for t in d.time[mask]])
                np.testing.assert_array_equal(d.x[mask], expected, err_msg=name)

    def test_portable_package_matches_dashboard_sources(self):
        root = Path(__file__).resolve().parent
        current = root / "results/current"
        manifest = json.loads((current / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["profile"], "field_trial_v2")
        self.assertEqual(manifest["horizon"], 0)
        self.assertEqual(set(manifest["models"]), {"modern_tcn", "hist_gbdt", "catboost"})
        self.assertEqual(manifest["models"]["modern_tcn"]["threshold"], 0.60)
        files = {"README.md": current / "README.md"}
        for name in ("detect.py", "example.json", "manifest.json"):
            files["current/" + name] = current / name
        for name, spec in manifest["models"].items():
            self.assertEqual(spec["file"], f"{name}_t0.onnx")
            self.assertEqual(spec["bytes"], (current / spec["file"]).stat().st_size)
            files["current/" + spec["file"]] = current / spec["file"]
        for name in ("__init__.py", "transforms.py"):
            files["wifi_models/" + name] = root / name
        for name in ("__init__.py", "outage.py", "field_trial.py"):
            files["wifi_qoe/" + name] = HERE / name
        with ZipFile(root / "results/WiFi-field-v2.zip") as archive:
            self.assertCountEqual(archive.namelist(), files)
            for name, path in files.items():
                self.assertEqual(archive.read(name), path.read_bytes(), name)

    def test_frozen_reference_matches_streaming_predictor(self):
        windows = self.data.x[self.data.held][::100]
        p, cuts = frozen_scores(windows)
        predictor = Predictor("hilog")
        full = np.zeros((*windows.shape[:2], len(FUSED)), dtype=np.float32)
        full[:, :, predictor.indices] = windows
        np.testing.assert_allclose(p, [predictor.score(x) for x in full], atol=2e-6)
        np.testing.assert_array_equal(cuts, predictor.thresholds)

    def test_slices_require_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing"
            with patch.object(log_paths, "ORIGINAL", missing):
                for args in ({}, {"root": missing}, {"root": log_paths.DEMO},
                             {"bundled": True, "root": missing}, {"bundled": True, "cases": missing}):
                    with self.subTest(args=args), self.assertRaises(ValueError):
                        load(**args)


class RawDatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for key in ("a", "b", "held"):
            logs = self.root / key / "hilog"
            logs.mkdir(parents=True)
            (logs / "hilog.001.20261119-200200.txt").write_bytes(
                b"".join(poll(t, t * 100, t) for t in range(8)))
        self.cases = self.write("cases.csv", self.row("a"), self.row("b"))

    def row(self, key, **changes):
        row = dict(session=key, group=key, path=key, source="player",
                   window_start="2026-11-19 20:02:02.000", window_end="2026-11-19 20:02:08.000",
                   start="2026-11-19 20:02:05.200", end="2026-11-19 20:02:05.900",
                   confidence="high", kind="buffer")
        return {**row, **changes}

    def write(self, filename, *rows):
        path = self.root / filename
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=labels.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_raw_warmup_ignore_and_horizon_boundary(self):
        ignore = self.row("held", confidence="ignore", kind="uncertain",
                          start="2026-11-19 20:02:04.100", end="2026-11-19 20:02:04.900")
        held = self.write("holdout.csv", self.row("held"), ignore)
        d = load(self.root, self.cases, held)
        self.assertEqual(d.x.shape, (17, 15, 15))
        np.testing.assert_array_equal(d.y[d.held], [[0, 1], [0, 0], [1, -1], [0, -1], [0, -1]])
        # Both pre-window polls and the ignored second remain in causal history.
        np.testing.assert_array_equal(np.isfinite(d.x[d.held, :, 0]).sum(1), [3, 4, 6, 7, 8])

    def test_reject_cross_split_leaks(self):
        for changes in ({"session": "a"}, {"group": "a"}, {"path": "a"}):
            held = self.write("holdout.csv", self.row("held", **changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load(self.root, self.cases, held)
