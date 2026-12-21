"""Exercise the checked-in dashboard weights without the local training directory."""
import json
import unittest

import numpy as np

from wifi_qoe.model import HERE
from wifi_qoe.panel import tree_archive
from wifi_qoe.stream import FUSED, qoe_slow
from .dataset import load
from .transforms import statistics
from .trees import INDICES, RESULTS, dashboard_models


class TreeDashboardTest(unittest.TestCase):
    def test_column_selection_preserves_exact_tree_statistics(self):
        x = np.random.default_rng(5).normal(size=(8, 15, 17)).astype(np.float32)
        selected = x[:, :, list(range(15))]
        np.testing.assert_array_equal(statistics(selected), statistics(selected.copy()))

    def test_export_matches_both_original_holdout_heads(self):
        data = load(bundled=True)
        x = np.full((data.held.sum(), 15, len(FUSED)), np.nan, dtype=np.float32)
        x[:, :, INDICES] = data.x[data.held]
        with np.load(RESULTS / "tree_scores.npz") as saved:
            np.testing.assert_array_equal(saved["session"], data.session)
            np.testing.assert_array_equal(saved["time"], data.time)
            for method, tree in dashboard_models().items():
                with self.subTest(method=method):
                    ref = saved[method][data.held]
                    predicted = np.stack([tree.score(row) for row in x])
                    np.testing.assert_allclose(predicted, ref, atol=1e-7, rtol=0)
                    np.testing.assert_array_equal(predicted >= tree.thresholds, ref >= tree.thresholds)

    def test_packaged_replay_separates_refit_and_archived_predictions(self):
        text = (HERE / "results/replay.html").read_text(encoding="utf-8")
        cases, _ = json.JSONDecoder().raw_decode(text.split("const data=", 1)[1])
        self.assertEqual(len(cases), 24)
        ap = next(c for c in cases if c["name"] == "ap_1221")
        self.assertEqual(ap["truth"], [0]*30 + [1]*31 + [0]*33)
        self.assertEqual(ap["outage_seconds"], list(range(34, 63)))
        self.assertEqual(ap["rules"][30:61].count(1), 26)
        self.assertEqual(ap["rules"][30:61].count(None), 1)
        self.assertEqual(sum(bool(q and q[1] == 5) for q in ap["report"][30:61]), 21)
        self.assertEqual(ap["slow"].count(1), 0)
        self.assertEqual(sum(r[1] for r in ap["strategy"][30:61]), 23)
        held = [c for c in cases if c["split"] == "holdout"]
        self.assertNotIn("field_trial", next(c for c in cases if c["name"] == "outage"))
        for model, expected in (("modern_tcn", (108, 53)), ("hist_gbdt", (114, 63)), ("catboost", (83, 17))):
            for group, counts in ((held, expected), ([ap], (17 if model == "modern_tcn" else 27, 2))):
                totals = tuple(sum(row[model][0] for c in group
                                   for y, row in zip(c["truth"], c["field_trial"], strict=True)
                                   if y == target and row and row[model][0] is not None) for target in (1, 0))
                self.assertEqual(totals, counts)
        for tree in ap["trees"].values():
            self.assertEqual(sum(r[1] for r in tree["rows"][30:61]), 0)
        for c in cases:
            self.assertEqual({int(k) for k, flags in c["rule_hits"].items() if any(flags)},
                             {k for k, hit in enumerate(c["rules"]) if hit})
            if c["split"] in ("holdout", "cv"):
                self.assertFalse(any(c["truth"][k] == 0 for k in c["outage_seconds"]))
        self.assertEqual(sum(c["slow"].count(1) for c in cases), 26)
        for c in cases:
            for report, lag, value in zip(c["report"], c["lag"], c["slow"], strict=True):
                self.assertEqual(qoe_slow(report, lag), "NA" if value is None else str(value))
        for method, archive in tree_archive().items():
            self.assertEqual(len(archive), 5007)
            visible = [c for c in cases if c["split"] != "field"]
            self.assertEqual(sum(sum(bool(r) for r in c["trees"][method]["cv"]) for c in visible), len(archive))
            for c in visible:
                rows = c["trees"][method]
                self.assertEqual(len(rows["rows"]), len(c["truth"]))
                if c["split"] == "holdout":
                    for live, saved in zip(rows["rows"], rows["cv"], strict=True):
                        if live and saved:
                            self.assertEqual(live[:4], saved)
                elif c["split"] == "cv":
                    self.assertTrue(any(a and b and a[:4] != b for a, b in zip(rows["rows"], rows["cv"])))
