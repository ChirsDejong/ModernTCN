"""Training device selection and portability of Apple GPU checkpoints."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from wifi_qoe import train
from wifi_qoe.predict import Predictor


class TrainingDeviceTest(unittest.TestCase):
    @patch.object(torch.backends.mps, "is_available", return_value=True)
    @patch.object(torch.cuda, "is_available", return_value=True)
    def test_cuda_then_mps_then_cpu(self, cuda, mps):
        self.assertEqual(train.training_device(), "cuda")
        cuda.return_value = False
        self.assertEqual(train.training_device(), "mps")
        mps.return_value = False
        self.assertEqual(train.training_device(), "cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires an Apple GPU")
    def test_mps_training_checkpoint_can_be_scored_on_cpu(self):
        config = train.TRIALS[2]
        rng = np.random.default_rng(42)
        x = rng.standard_normal((9, config["window"], len(train.FUSED)), dtype=np.float32)
        x[::2, :3] = np.nan
        y = rng.integers(0, 2, size=(9, 2)).astype(np.float32)
        y[0, 1] = -1
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scores = train.fit(x, y, np.arange(8), np.array([8]), config, train.columns(config, "hilog"),
                               [1], train.training_device(), (folder / "hilog.pt", [0.6, 0.52]))[1]
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_allclose(Predictor(results=folder).score(x[8]), scores[0], atol=1e-5)
