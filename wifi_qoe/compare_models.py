"""Recount the SWaT example, then time two classifiers with identical WiFi inputs."""
import argparse
from copy import copy
from datetime import datetime
import json
from pathlib import Path
import platform
from runpy import run_path
from time import perf_counter_ns
import warnings

import numpy as np
import torch
from torch import nn

from .bench_infer import one_cpu, SESSION, WARMUP
from .data import cases, device_path
from .model import HERE, ModernTCN, window_rows
from .predict import Predictor
from .stream import FUSED, features, recordings

REPEATS = 5


def footprint(model, nvars, steps):
    """Count only multiplies accumulated by the linear and convolution layers in use."""
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        macs += output.numel() * layer.weight[0].numel()

    hooks = [part.register_forward_hook(count) for part in model.modules()
             if isinstance(part, (nn.Conv1d, nn.Linear))]
    with torch.inference_mode():
        y = model.eval()(torch.zeros(1, nvars, steps))
    for hook in hooks:
        hook.remove()
    return dict(variables=nvars, steps=steps, output_shape=list(y.shape),
                parameters=sum(p.numel() for p in model.parameters()),
                parameters_by_layer={name: sum(p.numel() for p in part.parameters())
                                     for name, part in model.named_children()},
                conv_linear_macs=macs)


def swat():
    # SWaT.sh uses a different task. The imported helper layers are identical in both trees.
    detection = HERE.parent / "ModernTCN-detection"
    for layer in ("models/ModernTCN_Layer.py", "layers/RevIN.py"):
        if (detection / layer).read_bytes() != (HERE.parent / "ModernTCN-classification" / layer).read_bytes():
            raise ValueError(f"两份 {layer} 已经不同，需单独核对 SWaT 配置")
    detector = run_path(str(detection / "models/ModernTCN.py"))["ModernTCN"]
    # The unused forecasting head has pred_len=0, as in the original task script.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Initializing zero-element tensors")
        net = detector(task_name="anomaly_detection", patch_size=8, patch_stride=4, stem_ratio=6,
                       downsample_ratio=2, ffn_ratio=1, num_blocks=[3], large_size=[51], small_size=[5],
                       dims=[128], dw_dims=[256], nvars=51, c_in=(51,), revin=True, affine=False,
                       use_multi_scale=False, seq_len=100, target_window=0, head_dropout=0.)
    return footprint(net, 51, 100)


def matched_reference(predictor):
    # SelfRegulationSCP1 (classification.sh line 13), adapted to WiFi shape and output count.
    ref = copy(predictor)
    ref.model = ModernTCN(task_name="classification", patch_size=1, patch_stride=1, stem_ratio=6,
                          downsample_ratio=2, ffn_ratio=1, num_blocks=[1], large_size=[13], small_size=[5],
                          dims=[32], dw_dims=[256], nvars=15, c_in=(15,), revin=False, use_multi_scale=False,
                          seq_len=15, class_drop=0.1, class_num=2, head_dropout=0.)
    ref.model.head = nn.Identity()  # drop unused forecasting parameters in both classifiers
    ref.model.eval()
    return ref


def benchmark(root, vectors=False):
    cpu = one_cpu()[0] if platform.system() == "Windows" else None
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261216)
    model = Predictor()
    if model.config["window"] != 15 or len(model.indices) != 15:
        raise ValueError("参考配置只适用于 15 秒 × 15 个特征")
    variants = {"reference": matched_reference(model), "hilog": model}
    if vectors:
        # Match the full feature shape before Predictor.score does its normal column selection.
        examples = json.loads((HERE / "results/mobile/vectors.json").read_text(encoding="utf-8"))
        windows = []
        for example in examples.values():
            x = np.full((15, len(FUSED)), np.nan, dtype=np.float32)
            x[:, model.indices] = np.asarray(example["history"][0], dtype=np.float32)
            np.testing.assert_allclose(model.score(x), example["risk"][0], atol=1e-5)
            windows.append(x)
        windows *= 100
        source = "mobile/vectors.json (5 windows repeated 100 times)"
    else:
        device = device_path(root, cases("holdout.csv")[SESSION][0]["path"])
        windows = [x for _, x, down in window_rows(features(recordings(device)), 15)
                   if x is not None and not down]
        source = SESSION
    if not windows:
        raise ValueError("日志中没有可打分窗口")
    report = dict(started=datetime.now().astimezone().isoformat(timespec="seconds"),
                  torch=torch.__version__, python=platform.python_version(), cpu_index=cpu,
                  threads=1, batch=1, warmup=WARMUP, repeats=REPEATS, session_device=source,
                  windows_per_round=len(windows), swat=swat(),
                  scope="CPU Predictor.score with identical input selection, scaling and sigmoid. "
                        "Excludes logs and window preparation. SWaT is counted only. "
                        "Reference is an untrained SelfRegulationSCP1 configuration with WiFi I/O. "
                        "Neither model uses the generic forecasting head.")
    for name, predictor in variants.items():
        report[name] = dict(**footprint(predictor.model, 15, 15), rounds_ms=[])
        for x in windows[:WARMUP]:
            predictor.score(x)
    for i in range(REPEATS):
        order = list(variants) if i % 2 == 0 else list(reversed(variants))
        for name in order:
            predictor = variants[name]
            samples = []
            for x in windows:
                t = perf_counter_ns()
                predictor.score(x)
                samples.append((perf_counter_ns() - t) / 1e6)
            report[name]["rounds_ms"].append(np.percentile(samples, [50, 95]).tolist())
    for name in variants:
        p50, p95 = np.median(report[name]["rounds_ms"], axis=0)
        report[name].update(median_p50_ms=float(p50), median_p95_ms=float(p95))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--vectors", action="store_true", help="只用仓库中的五个验证样例，各重复 100 次")
    parser.add_argument("--output", type=Path, help="指定结果文件，默认仅在终端打印")
    args = parser.parse_args()
    output = benchmark(args.root, args.vectors)
    result = json.dumps(output, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
