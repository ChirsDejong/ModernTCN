import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wifi_models.dataset import Dataset
from wifi_models.train import experiment, false_alarm_cut, folds, loss, predict_windows, thresholds


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        group = np.repeat(["a", "b", "test"], 20)
        x = np.random.default_rng(7).normal(size=(60, 15, 15)).astype(np.float32)
        y = np.tile([[0, 0], [1, 0], [0, 1], [0, -1]], (15, 1)).astype(np.float32)
        self.data = Dataset(group, group, group == "test", np.arange(60), x, y, {})

    def test_groups_are_held_out_once(self):
        d = self.data
        count = np.zeros(len(d.x), dtype=int)
        for train, test, final in folds(d):
            self.assertFalse(d.held[train].any())
            self.assertTrue((d.held[test] == final).all())
            self.assertTrue(set(d.group[train]).isdisjoint(d.group[test]))
            self.assertEqual(len(train), 40 if final else 20)
            count[test] += 1
        np.testing.assert_array_equal(count, 1)

    def test_alarm_cut_respects_ties_and_budget(self):
        for dtype in (np.float32, np.float64):
            for x, expected in ((np.full(100, 0.9, dtype), 0), (np.linspace(0, 1, 40, dtype=dtype), 2)):
                self.assertEqual((x >= false_alarm_cut(x)).sum(), expected)
        with self.assertRaises(ValueError):
            false_alarm_cut([])

    def test_calibration_excludes_holdout_and_ongoing_stalls(self):
        d = self.data
        p = np.full_like(d.y, 0.25)
        p[d.held] = 1
        p[d.y[:, 0] == 1] = 1
        p[d.y[:, 1] != 0, 1] = 1
        np.testing.assert_allclose(thresholds(d, p), [0.25, 0.25], atol=1e-6)

    def test_missing_future_has_no_gradient(self):
        logits = torch.zeros(2, 2, requires_grad=True)
        loss(logits, torch.tensor([[1., -1.], [0., 1.]]), torch.ones(2)).backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[-1., 0.], [1., -1.]]) / 6)

    def test_saved_models_reproduce_both_heads(self):
        d = self.data
        with tempfile.TemporaryDirectory() as folder:
            for method, suffix in (("modern_tcn", "pt"), ("hist_gbdt", "joblib"), ("catboost", "joblib")):
                with self.subTest(method=method):
                    scores = experiment(d, method, 7, 1, "cpu", Path(folder))
                    path = Path(folder) / method / "7" / f"model.{suffix}"
                    p, flags = predict_windows(path, d.x[d.held])
                    np.testing.assert_allclose(p, scores[d.held], atol=1e-6)
                    np.testing.assert_array_equal(flags, scores[d.held] >= thresholds(d, scores))
                    with self.assertRaises(ValueError):
                        predict_windows(path, d.x[:, :-1])
