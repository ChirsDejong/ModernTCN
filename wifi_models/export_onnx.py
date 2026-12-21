"""Export the current ModernTCN and two trusted tree checkpoints to a staging directory."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from threadpoolctl import threadpool_limits

from wifi_qoe.model import COMPACT, normalize
from wifi_qoe.predict import Predictor
from .dataset import WINDOW, load
from .modern_tcn import keep_current
from .transforms import statistics

HERE = Path(__file__).resolve().parent
SEED = 20261216


class MobileModel(nn.Module):
    """Input is post-feature-extraction and pre-standardization, ordered oldest first."""

    def __init__(self, predictor):
        super().__init__()
        self.net = predictor.model
        self.config = predictor.config
        self.register_buffer("mean", predictor.mean)
        self.register_buffer("scale", predictor.scale)

    def forward(self, history):
        x = normalize(history, self.mean, self.scale, self.config)
        return self.net(x.transpose(1, 2).contiguous()).sigmoid()


def graph_bytes(model, shape):
    buf = io.BytesIO()
    torch.onnx.export(model.eval(), torch.zeros(shape), buf,
                      input_names=["history"], output_names=["risk"], opset_version=13)
    payload = buf.getvalue()
    onnx.checker.check_model(onnx.load_model_from_string(payload), full_check=True)
    return payload


def hist_graph(model):
    graph = to_onnx(model, initial_types=[("features", FloatTensorType([None, 210]))],
                    name="hist_gbdt", target_opset=17, options={"zipmap": False})
    # sklearn compares float32 features to float64 cutoffs. Rounding a <= cutoff
    # upwards would send one extra representable value into the left subtree.
    attrs = {a.name: a for a in graph.graph.node[0].attribute}
    values = attrs["nodes_values"].floats
    for i, (tree, node, mode) in enumerate(zip(attrs["nodes_treeids"].ints, attrs["nodes_nodeids"].ints,
                                                attrs["nodes_modes"].strings, strict=True)):
        if mode == b"LEAF":
            continue
        if mode != b"BRANCH_LEQ":
            raise ValueError("Expected numeric HistGBDT splits")
        cutoff = model._predictors[tree][0].nodes[node]["num_threshold"]
        rounded = np.float32(cutoff)
        values[i] = np.nextafter(rounded, np.float32(-np.inf)) if rounded > cutoff else rounded
    return graph


def cat_graph(model):
    # The exporter rejects floating class labels. Change only the in-memory
    # label metadata for 0 and 1, without touching the saved training artifact.
    metadata = model.get_metadata()
    classes = json.loads(metadata["class_params"])
    classes["class_label_type"] = "Integer"
    metadata["class_params"] = json.dumps(classes)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "catboost.onnx"
        model.save_model(str(path), format="onnx")
        graph = onnx.load(path)
    tree, mapping = graph.graph.node
    if tree.op_type != "TreeEnsembleClassifier" or mapping.op_type != "ZipMap":
        raise ValueError("Unexpected CatBoost graph")
    # Expose the probability tensor directly, with the same shape as HistGBDT.
    tree.output[1] = "probabilities"
    del graph.graph.node[1]
    graph.graph.output[1].CopyFrom(onnx.helper.make_tensor_value_info(
        "probabilities", onnx.TensorProto.FLOAT, ["N", 2]))
    del graph.metadata_props[:]  # Training trace and exporter options.
    return graph


def verify(blob, x, reference, threshold):
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    actual = np.array([session.run(["probabilities"], {"features": row[None]})[0][0, 1]
                       for row in x], dtype=np.float64)
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(actual >= threshold, reference >= threshold)
    return float(np.abs(actual - reference).max())


def export(run, out):
    data = load(bundled=True)
    windows = torch.from_numpy(data.x[data.held])
    predictor = Predictor()
    model = MobileModel(predictor)
    keep_current(model.net)
    payload = graph_bytes(model, (1, WINDOW, len(COMPACT)))
    blobs = {"modern_tcn_t0.onnx": payload}
    models = dict(modern_tcn=dict(file="modern_tcn_t0.onnx", bytes=len(payload),
                                  threshold=float(predictor.thresholds[0])))
    for method, convert in (("hist_gbdt", hist_graph), ("catboost", cat_graph)):
        c = joblib.load(run / method / str(SEED) / "model.joblib")
        if (c["method"], c["seed"], c["fields"], c["window"], c["horizons"][0]) != (
                method, SEED, COMPACT, WINDOW, 0):
            raise ValueError(f"{method} checkpoint does not match the current input")
        x = statistics(normalize(windows, c["mean"], c["scale"], {"inputs": "compact"}).numpy())
        estimator = c["state"][1][0]
        cut = float(c["thresholds"][0])
        np.testing.assert_array_equal(estimator.classes_, [0, 1])
        reference = estimator.predict_proba(x)[:, 1]
        graph = convert(estimator)
        graph.graph.name = f"{method}_t0"
        onnx.checker.check_model(graph)
        name = f"{graph.graph.name}.onnx"
        blob = blobs[name] = graph.SerializeToString()
        error = verify(blob, x, reference, cut)
        models[method] = dict(file=name, bytes=len(blob), threshold=cut,
                              mean=c["mean"].tolist(), scale=c["scale"].tolist())
        print(name, len(blob), "bytes, max error", error)

    report = dict(profile="field_trial_v2", fields=COMPACT, window=WINDOW,
                  horizon=0, compare=">=", models=models)
    out.mkdir(exist_ok=True, parents=True)
    for name, blob in blobs.items():
        (out / name).write_bytes(blob)
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="Trusted local experiment with both 20261216 tree checkpoints")
    parser.add_argument("--out", type=Path, default=HERE / "runs/onnx")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        export(args.run, args.out)
