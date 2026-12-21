"""Run both dashboard classifiers using just their exported numeric arrays."""
from functools import cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from wifi_qoe.model import COMPACT, HORIZONS
from wifi_qoe.stream import FUSED
from .transforms import statistics

RESULTS = Path(__file__).parent / "results"
METHODS = ("hist_gbdt", "catboost")
INDICES = [FUSED.index(k) for k in COMPACT]


class TreeModel:
    def __init__(self, method, directory=RESULTS):
        with np.load(directory / f"{method}.npz", allow_pickle=False) as f:
            self.params = dict(f)
        p = self.params
        if tuple(p["fields"]) != COMPACT or tuple(p["horizons"]) != HORIZONS or p["method"] != method:
            raise ValueError(f"{method} 看板权重与输入配置不匹配")
        self.method = method
        self.thresholds = p["thresholds"]
        self.window = int(p["window"])

    def score(self, window):
        """Identical float32 training statistics, including zero padding after scaling."""
        p = self.params
        x = np.take(window[-self.window:], INDICES, axis=1).astype(np.float32, copy=False)
        if len(x) < self.window:
            x = np.pad(x, ((self.window - len(x), 0), (0, 0)), constant_values=np.nan)
        z = np.nan_to_num(((x - p["mean"]) / p["scale"]).clip(-4, 4))
        v = statistics(z[None])[0]
        if self.method == "hist_gbdt":
            # Leaf nodes point back to themselves, so all trees can advance together.
            node = p["root"]
            for _ in range(int(p["depth"])):
                right = v[p["feature"][node]] > p["border"][node]
                node = np.where(right, p["right"][node], p["left"][node])
            values = p["value"][node]
        else:
            # CatBoost's symmetric trees use one bit per split, lowest bit first.
            bits = v[p["feature"]] > p["border"]
            node = p["root"] + bits @ p["bit"]
            values = p["value"][node]
        logits = p["bias"] + values.sum(axis=1)
        return 1 / (1 + np.exp(-logits))

    def decision(self, window):
        start = perf_counter_ns()
        p = self.score(window)
        elapsed = (perf_counter_ns() - start) / 1_000_000
        bad, forecast = p >= self.thresholds
        return dict(score=round(float(p[0]), 6), future=round(float(p[1]), 6),
                    bad=bool(bad), forecast=bool(forecast), infer_ms=elapsed,
                    threshold=float(self.thresholds[0]), future_threshold=float(self.thresholds[1]))


@cache
def dashboard_models():
    return {name: TreeModel(name) for name in METHODS}
