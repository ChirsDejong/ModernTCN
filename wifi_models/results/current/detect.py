"""Score a single 15-second Wi-Fi history with one current-only ONNX model."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from wifi_models.transforms import statistics
from wifi_qoe.field_trial import decision, has_packets, low_return, warming_up
from wifi_qoe.outage import outage_hint


HERE = Path(__file__).resolve().parent


class Detector:
    def __init__(self, name):
        manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        self.name = name
        if manifest["profile"] != "field_trial_v2" or manifest["horizon"] != 0:
            raise ValueError("仅支持 field_trial_v2 当前秒配置")
        self.fields = manifest["fields"]
        spec = manifest["models"][name]
        self.threshold = spec["threshold"]
        self.session = ort.InferenceSession(str(HERE / spec["file"]), providers=["CPUExecutionProvider"])
        self.tree = name != "modern_tcn"
        if self.tree:
            self.mean = np.array(spec["mean"], dtype=np.float32)
            self.scale = np.array(spec["scale"], dtype=np.float32)

    def predict(self, history, *, level=None):
        result = self.evaluate(history, level=level)
        return result["risk"], result["stalled"]

    def evaluate(self, history, *, level=None):
        x = np.asarray(history, dtype=np.float32)
        if x.shape != (15, 15) or not np.isfinite(x[-1]).all() or np.isinf(x).any():
            raise ValueError("输入必须为 15 秒 × 15 项指标，当前秒必须有效")
        x = x[None]
        if self.tree:
            z = np.nan_to_num(((x - self.mean) / self.scale).clip(-4, 4))
            risk = self.session.run(["probabilities"], {"features": statistics(z)})[0][0, 1]
        else:
            risk = self.session.run(["risk"], {"history": x})[0][0, 0]
        score = float(risk)
        window = x[0]
        bad, cut, reason = decision(self.name, score, self.threshold, level,
                                    self.tree and has_packets(window, self.fields),
                                    self.tree and outage_hint(window, self.fields),
                                    self.tree and low_return(window[-1], self.fields),
                                    warming=warming_up(window))
        return dict(model=self.name, risk=score, threshold=cut, stalled=bad,
                    reason=reason, assisted=reason in ("ap", "level"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("modern_tcn", "hist_gbdt", "catboost"))
    parser.add_argument("history", type=Path, nargs="?", default=HERE / "example.json")
    parser.add_argument("--level", type=int, choices=(4, 5), help="仅树模型使用当前秒应用等级，缺报时省略")
    args = parser.parse_args()
    detector = Detector(args.model)
    result = detector.evaluate(json.loads(args.history.read_text(encoding="utf-8")),
                               level=args.level)
    print(json.dumps(result))
