"""检查标注、独立留出与日志时段，按需生成一份新的训练清单。"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from math import ceil, floor
from pathlib import Path

from .stream import STAMP, file_streams, seconds

HERE = Path(__file__).resolve().parent
FIELDS = "session,group,path,window_start,window_end,start,end,confidence,kind,source".split(",")
SUPERVISED = {"high", "normal"}


def read_sessions(path):
    sessions = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} 表头需为 {','.join(FIELDS)}")
        for r in reader:
            at = f"{path} 第 {reader.line_num} 行"
            if None in r or any(not v or v.strip() != v for v in r.values()):
                raise ValueError(f"{at} 存在多余列、空字段或首尾空白")
            for field in ("window_start", "window_end", "start", "end"):
                try:
                    timestamp = datetime.fromisoformat(r[field])
                    if timestamp.tzinfo or timestamp.isoformat(" ", "milliseconds") != r[field]:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"{at} {field} 需使用 YYYY-MM-DD HH:MM:SS.mmm") from None
            if not r["window_start"] <= r["start"] < r["end"] <= r["window_end"]:
                raise ValueError(f"{at} 事件倒置、为空或超出业务窗口")
            if r["confidence"] == "high" and r["kind"] not in ("buffer", "freeze"):
                raise ValueError(f"{at} high 仅适用于经核验的 buffer 或 freeze")
            sessions[r["session"]].append(r)
    if not sessions:
        raise ValueError(f"{path} 没有标注行")
    return sessions


def check_session(name, rows):
    metadata = {(r["group"], r["path"], r["window_start"], r["window_end"]) for r in rows}
    if len(metadata) != 1:
        raise ValueError(f"{name} 同一窗口的组、设备或时间不一致")
    levels = {r["confidence"] for r in rows} - {"ignore"}
    if len(levels) != 1 or not levels <= SUPERVISED | {"proxy", "probe"}:
        raise ValueError(f"{name} 需有且只有一种非 ignore 标签 high、normal、proxy 或 probe")
    level = levels.pop()
    r = rows[0]
    if level == "normal" and (len(rows) != 1 or r["kind"] != "normal" or
                              r["start"] != r["window_start"] or r["end"] != r["window_end"]):
        raise ValueError(f"{name} normal 需单行覆盖已确认正常的完整窗口，kind 填 normal")
    seen, last_end = set(), {}
    for r in sorted(rows, key=lambda item: item["start"]):
        key = r["start"], r["end"], r["confidence"]
        if key in seen:
            raise ValueError(f"{name} {r['start']} 标注重复")
        seen.add(key)
        ignored = r["confidence"] == "ignore"
        if r["start"] < last_end.get(not ignored, ""):
            raise ValueError(f"{name} {r['start']} 事件与 ignore 重叠")
        last_end[ignored] = max(r["end"], last_end.get(ignored, ""))
    return level


def coverage(device, year=None):
    """Use file boundaries only. Effective polling coverage is checked after extraction."""
    bounds = []
    path = device / "hilog" if (device / "hilog").is_dir() else device
    for f, year in file_streams(path, "hilog.*.txt", year):
        first = next((line for line in f if STAMP.match(line)), None)
        f.seek(max(0, f.seek(0, 2) - 65536))
        last = next((line for line in reversed(f.read().splitlines()) if STAMP.match(line)), None)
        if not first or not last:
            raise ValueError(f"{f.name} 无法读取首尾时间戳")
        bounds.append(tuple(seconds(f"{year}-{s[:18].decode()}") for s in (first, last)))
    return bounds


def validate(root, cases, holdout, add=None):
    """Return (development, holdout) rows; never write to the inputs."""
    root = Path(root).resolve()
    development, held = [], []
    names, devices, splits, bounds = set(), {}, {}, {}
    windows = defaultdict(list)
    for path, output in ((cases, development), (add, development), (holdout, held)):
        if path is None:
            continue
        for name, rows in read_sessions(path).items():
            if name in names:
                raise ValueError(f"{name} 与其他清单的 session 重名")
            names.add(name)
            level = check_session(name, rows)
            r = rows[0]
            group, pattern = r["group"], r["path"]
            if Path(pattern).anchor or ".." in Path(pattern).parts:
                raise ValueError(f"{name} path 需为日志根目录下的相对路径")
            matches = list(root.glob(pattern))
            if len(matches) != 1 or not matches[0].resolve().is_relative_to(root):
                raise ValueError(f"{name} {pattern} 必须唯一匹配日志根目录内的设备目录")
            device = matches[0].resolve()
            if device not in bounds:
                bounds[device] = coverage(device)
            for event in rows:
                a, b = seconds(event["start"]), seconds(event["end"])
                if event["confidence"] != "ignore" and not any(a <= hi and lo < b for lo, hi in bounds[device]):
                    raise ValueError(f"{name} {event['start']} 所在事件没有 hilog 文件覆盖")
            if level in SUPERVISED:
                if splits.setdefault(group, output) is not output:
                    raise ValueError(f"{name} 分组 {group} 同时出现在开发和留出集")
                if devices.setdefault(device, group) != group:
                    raise ValueError(f"{name} 同一台设备的同批日志被分入不同 group")
                windows[device].append((floor(seconds(r["window_start"])), ceil(seconds(r["window_end"])), name))
            elif output is held:
                raise ValueError(f"{name} 留出集不能含 proxy 或 probe 样本")
            output.extend(rows)
    for periods in windows.values():
        periods.sort()
        for previous, current in zip(periods, periods[1:]):
            if current[0] < previous[1]:
                raise ValueError(f"{previous[2]} 与 {current[2]} 同一批日志的业务窗口按秒重叠")
    return development, held


def report(title, rows):
    labeled = [r for r in rows if r["confidence"] in SUPERVISED]
    counts = Counter(r["confidence"] for r in rows)
    print(f"{title} · {len({r['group'] for r in labeled})} 个监督分组，"
          f"{len({r['session'] for r in labeled})} 个监督窗口，标注行数 {dict(counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("上网慢日志"))
    parser.add_argument("--cases", type=Path, default=HERE / "cases.csv")
    parser.add_argument("--holdout", type=Path, default=HERE / "holdout.csv")
    parser.add_argument("--add", type=Path, help="包含新 session 的候选开发集标注表")
    parser.add_argument("--out", type=Path, help="创建合并后开发集 CSV，文件必须不存在")
    args = parser.parse_args()
    if args.out and not args.add:
        parser.error("--out 需配合 --add 使用")
    try:
        development, held = validate(args.root, args.cases, args.holdout, args.add)
        report("开发集", development)
        report("留出集", held)
        if args.out:
            with args.out.open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(development)
            print(f"已生成 {args.out}，原清单不变")
    except (csv.Error, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
