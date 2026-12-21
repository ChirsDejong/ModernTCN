"""在相同 hilog 窗口上比较 Wi-Fi 卡顿分类模型。"""
import argparse
from datetime import datetime
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from wifi_qoe.model import HERE
from .context import FIELDS
from .dataset import load
from .evaluate import write_report
from .train import METHODS, NEURAL, experiment

SEEDS = (20261216, 20261217, 20261218)


def device_for(method, requested):
    if method not in NEURAL:
        return "cpu"
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if method == "modern_tcn" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundled", action="store_true", help="使用随仓脱敏 hilog 切片做探索实验")
    source.add_argument("--root", type=Path, help="完整原始 hilog 日志根目录")
    parser.add_argument("--cases", type=Path, default=HERE / "cases.csv")
    parser.add_argument("--holdout", type=Path, default=HERE / "holdout.csv")
    parser.add_argument("--features", choices=FIELDS, default="compact", help="选择参与比较的 hilog 指标组")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--current-only", action="store_true", help="只训练当前秒，支持三个看板模型")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, help="新实验目录，默认 wifi_models/runs/时间戳")
    args = parser.parse_args()
    args.methods = args.methods or METHODS
    if args.epochs <= 0 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("轮次必须为正数，随机种子需在 0 到 2^32−1 之间")
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        parser.error("方法和种子不能重复")
    out = args.out or Path(__file__).parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    if out.exists():
        parser.error("输出目录已存在，请指定新目录")
    if args.bundled:
        print("使用随仓脱敏切片，仅供探索，不更新正式权重。", flush=True)
    data = load(args.root, args.cases, args.holdout, bundled=args.bundled, feature_set=args.features)
    if args.current_only:
        data.y = data.y[:, :1]
    print(f"输入 {data.x.shape}，开发 {(~data.held).sum()}，留出 {data.held.sum()}，输出 {out}", flush=True)
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    devices = {m: device_for(m, args.device) for m in args.methods}
    with threadpool_limits(limits=1):
        for method in args.methods:
            for seed in args.seeds:
                print(method, seed, devices[method], flush=True)
                experiment(data, method, seed, args.epochs, devices[method], out)
    result = write_report(data, out, args.methods, args.seeds, args.epochs, devices, args.bundled)
    print(result.filter(items=["cv_auc", "now_auc", "now_fpr", "hit", "by_end", "early_auc"]).round(3))
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
