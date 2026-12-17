"""Offline review. Player evidence proposes events, network telemetry only adds context."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

from . import label_signals, prelabel
from .labels import coverage, read_sessions
from .log_paths import matching_devices, replay_root
from .stream import EPOCH, seconds

HERE = Path(__file__).resolve().parent


def ms(value):
    return round(seconds(value) * 1000)


def stamp(value):
    return (EPOCH + timedelta(milliseconds=value)).isoformat(" ", timespec="milliseconds")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def checked_ranges(meta, ranges):
    """Only intervals expressly added by the reviewer can be saved or exported."""
    result = []
    for entry in ranges:
        a, b = entry["start"], entry["end"]
        if (type(a) is not int or type(b) is not int or
                not meta["lo"] <= a < b <= meta["hi"]):
            raise ValueError("请检查开始和结束时间，标注需落在当前日志时间内。")
        result.append(dict(start=a, end=b))
    result.sort(key=lambda e: e["start"])
    if any(a["end"] > b["start"] for a, b in zip(result, result[1:])):
        raise ValueError("与已经标记的卡顿时段重叠，请修改原有记录或调整时间。")
    return result


class Store:
    def __init__(self, root, work=None):
        self.root = replay_root(root)
        self.work = work or HERE / "work" / "baseline"
        self.work.mkdir(exist_ok=True, parents=True)
        self.files = {}
        self.meta = {}
        self.folders = {}
        for split in ("holdout", "cases"):
            sessions = read_sessions(HERE / f"{split}.csv")
            for name, rows in sessions.items():
                r = rows[0]
                matches = matching_devices(self.root, r["path"])
                if len(matches) != 1 or not (matches[0] / "hilog").is_dir():
                    continue
                device = matches[0].resolve()
                if not device.is_relative_to(self.root):
                    continue
                self.folders[name] = device
                self.meta[name] = dict(name=name, path=r["path"], split=split,
                                       lo=ms(r["window_start"]), hi=ms(r["window_end"]))
        devices = {f.parent.parent.resolve() for f in self.root.rglob("hilog.*.txt")
                   if f.parent.name == "hilog" and f.resolve().is_relative_to(self.root)}
        for device in sorted(devices):
            relative = device.relative_to(self.root).as_posix()
            key = "video_" + sha256(relative.encode()).hexdigest()[:10]
            # Do not join separate captures across a gap between rotation files.
            spans = []
            for a, b in sorted(coverage(device)):
                if spans and a <= spans[-1][1] + 5:
                    spans[-1][1] = max(b, spans[-1][1])
                else:
                    spans.append([a, b])
            for j, (a, b) in enumerate(spans):
                name = f"{key}_{j+1}"
                self.folders[name] = device
                self.meta[name] = dict(name=name, path=relative, split="new",
                                       lo=round(a*1000), hi=round(b*1000)+1)
        if not self.meta:
            raise ValueError("未找到可标注的设备目录，请检查日志根目录和 hilog.*.txt 文件。")

    def identity(self, name):
        if name not in self.meta:
            raise ValueError("未知标注窗口。")
        device = self.folders[name]
        if device not in self.files:
            digest = sha256(str(device).encode())
            for folder, pattern in (("hilog", "hilog.*.txt"), ("kmsg", "hilog_kmsg.*")):
                for f in sorted((device / folder).glob(pattern)):
                    stat = f.stat()
                    digest.update(f"{f.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
            self.files[device] = digest.hexdigest()[:16]
        return self.files[device]

    def draft_path(self, name):
        return self.work / f"{self.identity(name)}_{name}.json"

    def load(self, name):
        key = self.identity(name)
        device, meta = self.folders[name], self.meta[name]
        code = sha256(b"".join((HERE / p).read_bytes() for p in
                               ("prelabel.py", "label_signals.py", "stream.py", "kmsg.py"))).hexdigest()[:10]
        cache = self.work / f"signals_{key}_{code}.json"
        if not cache.exists():
            write_json(cache, dict(proposals=prelabel.extract(device),
                                   observations=label_signals.extract(device)))
        parsed = json.loads(cache.read_text(encoding="utf-8"))
        lo, hi = meta["lo"], meta["hi"]
        initial = []
        for e in parsed["proposals"]:
            a, b = max(lo, round(e["start"]*1000)), min(hi, round(e["end"]*1000))
            if a < b:
                initial.append(dict(start=a, end=b, kind=e["kind"], source=e["source"], evidence=e["evidence"]))
        path = self.draft_path(name)
        draft = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(ranges=[], revision=0)
        obs = [[int(t)*1000, v["kib"], v["rx"], v["scan"], v["down"], v["k"], v["kscan"],
                v["kms"], v["roam"]] for t, v in parsed["observations"].items()
               if int(t)*1000 < hi and (int(t)+1)*1000 > lo]
        return dict(meta=meta, draft=draft, obs=obs, candidates=initial,
                    kernel=any((device / "kmsg").glob("hilog_kmsg.*")))

    def save(self, name, draft, export=False):
        path = self.draft_path(name)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"revision": 0}
        if draft.get("revision") != old["revision"]:
            raise ValueError("另一页已修改此窗口。请刷新页面，避免覆盖已有标注。")
        ranges = checked_ranges(self.meta[name], draft["ranges"])
        result = dict(revision=old["revision"] + 1, ranges=ranges)
        if export:
            if not ranges:
                raise ValueError("请先添加至少一段卡顿。")
            directory = self.work / "exports"
            directory.mkdir(exist_ok=True)
            dest = directory / f'{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
            with dest.open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("session", "start", "end"))
                for r in ranges:
                    writer.writerow((name, stamp(r["start"]), stamp(r["end"])))
            result["path"] = str(dest)
        write_json(path, result)
        return result
