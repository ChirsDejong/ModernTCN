"""按日志时间逐秒回放，或从标准输入读取实时 hilog。"""

import argparse
import csv
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from math import ceil, floor
from pathlib import Path

import torch

from .data import cases, device_path
from .predict import Predictor
from .stream import buckets, file_streams, qoe_slow, recordings, seconds, wall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="设备目录、hilog 目录、单文件或 -（标准输入）")
    inputs.add_argument("--case", help="按案例名选择播放时段，如 taobao_w1")
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--half-second", action="store_true", help="默认 hilog 每 0.5 秒滚动判断，仍使用原始 1 秒采样")
    parser.add_argument("--relative", choices=("site_limit", "pooled"), help="hilog 近 60 秒相对风险实验")
    parser.add_argument("--adaptive", action="store_true", help="hilog 按近期收包、时延和信号动态调整阈值，并输出两个阈值")
    parser.add_argument("--activity", type=Path, help="配合 --adaptive 回放前台视频的亮灭屏、主动暂停和播放操作表")
    parser.add_argument("--framework", action="store_true", help="不输入厂商 RTT 与重传率")
    parser.add_argument("--fused", action="store_true", help="启用 hilog + kmsg 模型")
    parser.add_argument("--kmsg", type=Path, help="kmsg 目录或文件，会启用融合模型")
    parser.add_argument("--year", type=int, help="无日期文件名的年份，标准输入默认本年")
    parser.add_argument("--speed", type=float, default=0, help="回放倍速，1 为原速，0 为尽快输出")
    parser.add_argument("--output", type=Path, help="保存为 CSV，默认逐行输出到控制台")
    args = parser.parse_args()
    if args.speed < 0:
        parser.error("倍速必须非负")
    fused = args.fused or args.kmsg is not None
    if args.activity and (not args.adaptive or args.input == "-"):
        parser.error("--activity 需与 --adaptive 和离线输入一起使用")
    if args.adaptive and (args.relative or args.half_second or args.framework or fused):
        parser.error("--adaptive 只用于默认整秒 hilog 模型，不能与其他实验叠加")
    if args.framework and fused:
        parser.error("--framework 仅使用 hilog")
    if args.relative and (args.framework or fused):
        parser.error("--relative 只用于默认 hilog 权重")
    if args.half_second and (fused or args.framework or args.relative):
        parser.error("--half-second 仅支持默认 hilog 模型")
    start = end = None
    if args.input == "-":
        if args.kmsg or args.speed:
            parser.error("实时输入不使用回放倍速和旁路文件，融合时请按时间合并两种日志")
        raw = buckets([(sys.stdin.buffer, args.year or datetime.now().year)], "mixed" if fused else "hilog")
        rows = ((t, b) for t, b in raw if b.get("hilog"))
    else:
        if args.case:
            mapping = {**cases(), **cases("holdout.csv")}
            if args.case not in mapping:
                parser.error("可用案例 " + ", ".join(mapping))
            r = mapping[args.case][0]
            path = device_path(args.root, r["path"])
            start, end = floor(seconds(r["window_start"])), ceil(seconds(r["window_end"]))
        else:
            path = Path(args.input)
        kmsg = args.kmsg
        if fused and kmsg is None:
            device = path.parent if path.is_file() else path
            kmsg = (device.parent if device.name == "hilog" else device) / "kmsg"
        rows = recordings(path, kmsg, args.year)

    report_time, report = None, None

    def observe(t, bucket):
        nonlocal report_time, report
        report_time, report = t, bucket.get("report")

    def observed(source):
        for t, bucket in source:
            observe(t, bucket)
            yield t, bucket

    torch.set_num_threads(1)
    if args.relative:
        from .relative import RelativePredictor
        predictor = RelativePredictor(args.relative)
    else:
        predictor = Predictor("fused" if fused else "framework" if args.framework else "hilog")
    if args.adaptive:
        from .adaptive import output as adaptive_output, read_activity
        try:
            events = read_activity(args.activity) if args.activity else ()
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(str(exc))
        predictions = adaptive_output(predictor, observed(rows), start, end, events)
        stamp, period = wall, 1
    elif args.half_second:
        from .half_second import interleaved, stamp
        if args.input == "-":
            streams = [(sys.stdin.buffer, args.year or datetime.now().year)]
        else:
            path = path / "hilog" if (path / "hilog").is_dir() else path
            streams = file_streams(path, "hilog.*.txt", args.year)
        predictions = interleaved(streams, predictor, start, end, on_second=observe)
        period = 0.5
    else:
        predictions = predictor.output(observed(rows), start, end)
        stamp, period = wall, 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output.open("w", newline="", encoding="utf-8-sig")
    else:
        output = nullcontext(sys.stdout)
    with output as f:
        writer = csv.writer(f, lineterminator="\n")
        header = ("一秒窗口起点" if args.half_second else "观测秒", "当前", "当前风险分", "第3秒", "第3秒风险分", "依据", "内核匹配")
        writer.writerow(header + (("当前阈值", "第3秒阈值") if args.adaptive else ()) + ("QOE_SLOW",))
        previous = None
        n = 0
        for t, row in predictions:
            if args.speed and previous is not None and t == previous + period:
                deadline += period / args.speed
                time.sleep(max(0, deadline - time.monotonic()))
            else:
                deadline = time.monotonic()
            previous = t
            writer.writerow((stamp(t), *row, qoe_slow(report if report_time == floor(t) else None)))
            f.flush()
            if row[4] != "数据不足":
                n += 1
        if not n:
            print("没有可识别的主接口轮询，请核对日志格式、连接回调和 AIWifiInfo。", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (BrokenPipeError, KeyboardInterrupt):
        pass
