"""Streaming inference for one device, using the same feature and window code as training."""
from time import perf_counter_ns

import numpy as np
import torch

from .model import HERE, HORIZONS, classifier, normalize, window_rows
from .stream import FUSED, features


def timed_score(model, x):
    """Wall time of one CPU score call, including input selection and normalization."""
    start = perf_counter_ns()
    scores = model.score(x)
    return scores, round((perf_counter_ns() - start) / 1_000_000, 6)


class Predictor:
    def __init__(self, mode="hilog", results=None):
        ckpt = torch.load((results or HERE / "results") / f"{mode}.pt", map_location="cpu", weights_only=True)
        self.config = ckpt["config"]
        self.indices = [FUSED.index(k) for k in ckpt["fields"]]
        self.model = classifier(self.config, len(self.indices))
        self.model.load_state_dict(ckpt["state"])
        self.model.eval()
        self.mean, self.scale = ckpt["mean"], ckpt["scale"]
        self.thresholds = np.array(ckpt["thresholds"])

    @torch.inference_mode()
    def score(self, x):
        z = torch.from_numpy(x[:, self.indices]).unsqueeze(0)
        z = normalize(z, self.mean, self.scale, self.config)
        return self.model(z.transpose(1, 2).contiguous()).sigmoid()[0].numpy()

    def run(self, observations, start=None, end=None):
        for t, x, down in window_rows(observations, self.config["window"]):
            if end is not None and t >= end:
                break
            if start is not None and t < start:
                continue
            if down or x is None:
                yield t, None, "已断开" if down else "数据不足", 0
                continue
            yield t, self.score(x), "模型", int(x[-1, FUSED.index("k_station")])

    def output(self, rows, start=None, end=None):
        for t, p, status, match in self.run(features(rows), start, end):
            if p is None:
                yield t, ("差" if status == "已断开" else "未知", "", "未知", "", status, match)
                continue
            result = []
            for j in range(len(HORIZONS)):
                result.extend(("差" if p[j] >= self.thresholds[j] else "好", f"{p[j]:.6f}"))
            yield t, (*result, status, match)
