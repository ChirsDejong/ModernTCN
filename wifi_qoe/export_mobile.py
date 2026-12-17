"""Export the default hilog classifier and verify desktop inference on real windows."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from .data import cases, device_path
from .model import HERE, HORIZONS, normalize, window_rows
from .predict import Predictor
from .prepare import cache_name
from .stream import FUSED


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


class Affine(nn.Module):
    """Replace the standalone inference BatchNorm1d for the Lite converter."""

    def __init__(self, bn):
        super().__init__()
        weight = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach()
        self.register_buffer("a", weight[None, :, None])
        self.register_buffer("b", (bn.bias - weight * bn.running_mean).detach()[None, :, None])

    def forward(self, x):
        return x * self.a + self.b


class LiteModel(MobileModel):
    """The caller fills missing history rows with the column means for this graph."""

    def forward(self, history):
        x = ((history - self.mean) / self.scale).clamp(-4, 4)
        return self.net(x.transpose(1, 2).contiguous()).sigmoid()


def graph_bytes(model, shape):
    buf = io.BytesIO()
    torch.onnx.export(model.eval(), torch.zeros(shape), buf,
                      input_names=["history"], output_names=["risk"], opset_version=13)
    payload = buf.getvalue()
    onnx.checker.check_model(onnx.load_model_from_string(payload), full_check=True)
    return payload


def real_windows(path, length):
    with np.load(path) as cache:
        if tuple(cache["fields"]) != FUSED:
            raise ValueError("缓存字段已变化，请重新运行 wifi_qoe.prepare")
        samples = ((s, x if np.isfinite(x[0]) else None, down)
                   for s, x, down in zip(cache["t"], cache["x"], cache["down"]))
        for _, window, down in window_rows(samples, length):
            if window is not None and not down:
                yield window


def parity(reference, actual, thresholds):
    if reference.shape != actual.shape:
        raise ValueError("预测行数或列数不一致")
    maximum = np.max(np.abs(reference - actual), axis=0)
    mismatch = int(np.any((reference >= thresholds) != (actual >= thresholds), axis=1).sum())
    if not np.isfinite(maximum).all() or maximum.max() > 1e-5 or mismatch:
        raise ValueError(f"导出结果不一致，最大误差 {maximum}，判定不同的窗口 {mismatch}")
    return dict(max_absolute_error=maximum.tolist(), decision_mismatches=mismatch)


def save(dest, name, model, contract):
    (dest / name).write_bytes(model)
    manifest = dict(file=name, sha256=sha256(model).hexdigest(), bytes=len(model), **contract)
    filename = "manifest.json" if name.endswith(".onnx") else "lite_manifest.json"
    (dest / filename).write_text(json.dumps(manifest, allow_nan=False, indent=2), encoding="utf-8")
    print(name, len(model), "bytes", manifest["verification"], flush=True)


def convert_lite(dest, x, reference, contract):
    work = HERE / "work" / "lite"
    if not (work / "mindspore-lite-2.6.0-linux-x64").is_dir():
        raise FileNotFoundError("请按 MOBILE.md 将已校验的 Linux x64 端侧包解压至 work/lite")
    predictor = Predictor()
    if predictor.config["inputs"] != "compact" or x.shape[1:] != (15, 15):
        raise ValueError("此版端侧适配与 C 校验器只适用于 15 秒 × 15 个特征的精简配置")
    model = LiteModel(predictor)
    block = model.net.stages[0].blocks[0]
    block.norm = Affine(block.norm)
    (work / "finite.onnx").write_bytes(graph_bytes(model, (1, 15, 15)))
    np.where(np.isnan(x), predictor.mean.numpy(), x).astype("<f4").tofile(work / "inputs.bin")
    # With this model, general graph optimizations gave different risk scores.
    subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "sh", "-ec", """
        m=$PWD/mindspore-lite-2.6.0-linux-x64
        export LD_LIBRARY_PATH="$m/runtime/lib:$m/runtime/third_party/glog:$m/tools/converter/lib"
        "$m/tools/converter/converter/converter_lite" --fmk=ONNX --modelFile=finite.onnx \
            --outputFile=hilog --saveType=MINDIR_LITE --optimize=none
        gcc -O2 ../../results/mobile/lite_verify.c -I"$m/runtime" -L"$m/runtime/lib" \
            -lmindspore-lite -o verify
        ./verify hilog.ms inputs.bin outputs.bin
    """], cwd=work, check=True)
    actual = np.fromfile(work / "outputs.bin", dtype="<f4").reshape(-1, 2)
    contract["input"]["padding"] = "finite only: replace JSON null with the corresponding column mean"
    contract["verification"].update(parity(reference, actual, predictor.thresholds))
    contract.update(runtime="MindSpore Lite 2.6.0, Linux x64 CPU", optimize="none")
    save(dest, "hilog.ms", (work / "hilog.ms").read_bytes(), contract)


def export(root, lite):
    torch.set_num_threads(1)
    predictor = Predictor()
    fields = [FUSED[i] for i in predictor.indices]
    shape = (1, predictor.config["window"], len(fields))
    payload = graph_bytes(MobileModel(predictor), shape)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    devices = {device_path(root, rows[0]["path"])
               for labels in ("cases.csv", "holdout.csv") for rows in cases(labels).values()}
    real, reference, actual, timings, vectors = [], [], [], [], {}
    cold = 0
    for device in sorted(devices):
        for w in real_windows(cache_name(device, root), predictor.config["window"]):
            x = np.ascontiguousarray(w[None, :, :][:, :, predictor.indices])
            expected = predictor.score(w)
            reference.append(expected)
            if lite:
                real.append(x[0])
            start = perf_counter_ns()
            actual.append(session.run(["risk"], {"history": x})[0][0])
            timings.append((perf_counter_ns() - start) / 1e6)
            labels = expected >= predictor.thresholds
            partial = bool(np.isnan(x).any())
            cold += int(partial)
            key = "cold" if partial else "full_" + "".join(str(int(v)) for v in labels)
            if key not in vectors:
                vectors[key] = dict(history=np.where(np.isnan(x), None, x).tolist(),
                                    risk=[expected.tolist()], bad=labels.tolist())
    result = HERE / "results"
    dest = result / "mobile"
    dest.mkdir(exist_ok=True)
    contract = dict(source="hilog.pt", source_sha256=sha256((result / "hilog.pt").read_bytes()).hexdigest(),
                    input=dict(name="history", dtype="float32", shape=shape, fields=fields,
                               order="batch,time_oldest_first,feature", step_seconds=1,
                               padding="NaN (JSON null) or feature means", means=predictor.mean.tolist()),
                    output=dict(name="risk", dtype="float32", shape=[1, len(HORIZONS)],
                                horizons_seconds=HORIZONS, compare=">=", thresholds=predictor.thresholds.tolist()),
                    verification=dict(devices=len(devices), windows=len(reference), cold_start_windows=cold))
    contract["verification"].update(parity(np.array(reference), np.array(actual), predictor.thresholds))
    ops = sorted({n.op_type for n in onnx.load_model_from_string(payload).graph.node})
    save(dest, "hilog.onnx", payload, dict(**contract, opset=13, operators=ops,
        versions=dict(torch=torch.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__),
        ort_call_ms_p50_p95_p99=np.percentile(timings[50:], [50, 95, 99]).tolist()))
    (dest / "vectors.json").write_text(json.dumps(vectors, allow_nan=False, indent=2), encoding="utf-8")
    if lite:
        convert_lite(dest, np.array(real), np.array(reference), contract)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--lite", action="store_true", help="额外通过 WSL Ubuntu 转换并核对 MindSpore Lite")
    args = parser.parse_args()
    export(args.root, args.lite)
