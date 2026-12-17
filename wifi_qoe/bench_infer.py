"""Measure one-device CPU replay and model cost in separate processes (Windows)."""

import argparse
import csv
import ctypes as ct
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns, process_time_ns


MODES = ("hilog", "fused", "framework")
SESSION = "ecnu_roam_pm_video"
WARMUP = 50
REPEATS = 3


def one_cpu():
    # Only the short-lived worker is pinned. Choose from its permitted processors.
    api = ct.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = ct.c_void_p
    handle = ct.c_void_p(api.GetCurrentProcess())
    allowed, system = ct.c_size_t(), ct.c_size_t()
    if not api.GetProcessAffinityMask(handle, ct.byref(allowed), ct.byref(system)):
        raise ct.WinError(ct.get_last_error())
    cpu = allowed.value.bit_length() - 1
    if not api.SetProcessAffinityMask(handle, ct.c_size_t(1 << cpu)):
        raise ct.WinError(ct.get_last_error())

    class Counters(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                    ("peak", ct.c_size_t), ("current", ct.c_size_t), ("other", ct.c_size_t * 6)]

    def memory():
        counters = Counters()
        counters.size = ct.sizeof(counters)
        if not api.K32GetProcessMemoryInfo(handle, ct.byref(counters), counters.size):
            raise ct.WinError(ct.get_last_error())
        return {"rss_bytes": counters.current, "peak_rss_bytes": counters.peak}

    return cpu, memory


def model_cost(predictor, example, path):
    import torch

    macs, largest = 0, 0

    def record(layer, inputs, output):
        nonlocal macs, largest
        macs += output.numel() * layer.weight[0].numel()
        largest = max(largest, output.numel() * output.element_size())

    model = predictor.model
    hooks = [m.register_forward_hook(record) for m in model.modules()
             if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))]
    predictor.score(example)
    for h in hooks:
        h.remove()

    def size(tensors):
        return sum(t.numel() * t.element_size() for t in tensors)

    return dict(checkpoint_bytes=path.stat().st_size, parameters=sum(p.numel() for p in model.parameters()),
                parameters_bytes=size(model.parameters()), model_buffers_bytes=size(model.buffers()),
                mean_scale_threshold_bytes=size([predictor.mean, predictor.scale]) + predictor.thresholds.nbytes,
                fields=len(predictor.indices), window_seconds=len(example),
                selected_window_bytes=example[:, predictor.indices].nbytes, full_window_bytes=example.nbytes,
                conv_linear_macs=macs, largest_conv_linear_output_bytes=largest)


def timing(latencies, elapsed_ns, cpu_ns):
    import numpy as np

    ms = np.asarray(latencies) / 1e6
    return dict(count=len(ms), wall_s=elapsed_ns / 1e9, cpu_s=cpu_ns / 1e9,
                mean_ms=float(ms.mean()), p50_ms=float(np.percentile(ms, 50)),
                p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)),
                throughput_per_s=len(ms) * 1e9 / elapsed_ns, cpu_ms_per_row=cpu_ns / len(ms) / 1e6)


def measure(mode, root):
    cpu, memory = one_cpu()
    start = perf_counter_ns()
    import numpy as np
    import torch

    from .data import cases, device_path
    from .model import HERE, window_rows
    from .predict import Predictor
    from .prepare import cache_name
    from .stream import recordings, wall

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import_ms = (perf_counter_ns() - start) / 1e6
    device = device_path(root, cases("holdout.csv")[SESSION][0]["path"])
    kernel = device / "kmsg" if mode == "fused" else None
    files = list((device / "hilog").glob("hilog.*.txt"))
    if kernel:
        files += list(kernel.glob("hilog_kmsg.*"))

    footprint = {"before_load": memory()}
    start = perf_counter_ns()
    predictor = Predictor(mode)
    load_ms = (perf_counter_ns() - start) / 1e6
    footprint["after_load"] = memory()

    # Time the actual stream including parsing, windowing, formatting and CSV output.
    latencies = []
    scored = 0
    with open(os.devnull, "w", newline="", encoding="utf-8") as sink:
        writer = csv.writer(sink)
        cpu_start = process_time_ns()
        begin = previous = perf_counter_ns()
        for stamp, row in predictor.output(recordings(device, kernel)):
            writer.writerow((wall(stamp), *row))
            sink.flush()
            scored += row[4] == "模型"
            now = perf_counter_ns()
            latencies.append(now - previous)
            previous = now
        replay = timing(latencies, perf_counter_ns() - begin, process_time_ns() - cpu_start)
    footprint["after_replay"] = memory()
    replay.update(model_rows=scored, input_files=len(files), input_bytes=sum(p.stat().st_size for p in files))

    # Allocate cached windows after measuring streaming memory. Exclude disconnected seconds.
    with np.load(cache_name(device, root)) as cache:
        source = ((s, x if np.isfinite(x[0]) else None, d)
                  for s, x, d in zip(cache["t"], cache["x"], cache["down"]))
        windows = [w for _, w, down in window_rows(source, predictor.config["window"])
                   if w is not None and not down]
    if len(windows) != scored or not scored:
        raise ValueError("原始回放和缓存的有效窗口不一致，请重新运行 wifi_qoe.prepare")
    for w in windows[:WARMUP]:
        predictor.score(w)
    latencies = []
    cpu_start = process_time_ns()
    begin = perf_counter_ns()
    for _ in range(REPEATS):
        for w in windows:
            start = perf_counter_ns()
            predictor.score(w)
            latencies.append(perf_counter_ns() - start)
    model_time = timing(latencies, perf_counter_ns() - begin, process_time_ns() - cpu_start)
    cost = model_cost(predictor, windows[0], HERE / "results" / f"{mode}.pt")
    return dict(cpu_index=cpu, torch=torch.__version__, numpy=np.__version__, import_ms=import_ms,
                load_ms=load_ms, memory=footprint, model=cost, replay=replay, score=model_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("本脚本通过 Windows 进程接口绑定单核和测量工作集")
    if args.worker:
        print(json.dumps(measure(args.worker, args.root)))
    else:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        report = dict(started_at=datetime.now().astimezone().isoformat(), cpu=cpu, python=platform.python_version(),
                      os=platform.platform(), session_device=SESSION, threads=1, batch=1, warmup=WARMUP,
                      repeats=REPEATS, modes={})
        for mode in MODES:
            command = [sys.executable, "-m", "wifi_qoe.bench_infer", "--worker", mode, "--root", str(args.root)]
            report["modes"][mode] = json.loads(subprocess.check_output(command))
            print(mode, report["modes"][mode]["score"], flush=True)
        output = Path(__file__).parent / "results" / "inference_benchmark.json"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
