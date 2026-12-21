"""Offline player evidence only. Never use network quality or a model score as truth."""
import re
from pathlib import Path

from .stream import STAMP, file_streams, seconds


_STREAM = re.compile(rb"\[s-(\d+)\]")
_ENTER = re.compile(rb"enterbuffering\s*:\s*([01])\b")
_TB = re.compile(rb"TBPlayer:\s*\[(log_[^]]+)\].*?kCore(BufferingStarted|BufferingEnded|Paused|Error|Release)\b")
_JANK = re.compile(rb"LAST_FLUSH_TIME:(\d+)#DURATION:(\d+)")
_FOCUS = re.compile(rb"OnForegroundApplicationChanged bundleName: ([^,]+),.*isFocused: 0\b")
# Longer AVCodec intervals frequently refer to an abandoned or reused surface.
_MAX_SECONDS = 60


def _time(line, year):
    if STAMP.match(line):
        try:
            return seconds(f"{year}-{line[:18].decode('ascii')}")
        except ValueError:
            pass
    return None


def _event(line):
    if match := _TB.search(line):
        return match[1], "core", match[2]
    stream = _STREAM.search(line)
    if not stream:
        return None
    if b"send buffering start event" in line:
        return stream[1], "notify", b"BufferingStarted"
    if b"processBufferingEnded" in line:
        return stream[1], "notify", b"BufferingEnded"
    if match := _ENTER.search(line):
        return stream[1], "enter", b"BufferingStarted" if match[1] == b"1" else b"BufferingEnded"
    return None


def extract(device: Path, year=None) -> list[dict]:
    """Return proposed half-open intervals in device wall seconds; review is required."""
    pending, pairs, freezes = {}, [], []
    last = None
    path = Path(device)
    for f, year in file_streams(path / "hilog" if (path / "hilog").is_dir() else path, "hilog.*.txt", year):
        # Do not export arbitrary directory names, identifiers, log text or player IDs.
        match = re.match(r"hilog\.(\d+)\.", Path(f.name).name)
        ref = match[0][:-1] if match else "hilog"
        line = b""
        for n, line in enumerate(f, 1):
            if n == 1 and pending:
                start = _time(line, year)
                if start is None or last is None or start - last > 2:
                    pending.clear()
            if (b"buffering" not in line and b"processBufferingEnded" not in line
                    and b"kCore" not in line and b"AVCODEC_JANK_FAULT" not in line
                    and b"OnForegroundApplicationChanged" not in line):
                continue
            t = _time(line, year)
            if t is None:
                continue
            src = f"{ref}:{n}"
            if b"AVCODEC_JANK_FAULT" in line:
                if match := _JANK.search(line):
                    # LAST_FLUSH_TIME is microseconds since Unix epoch; these logs use UTC+8.
                    a = int(match[1]) // 1000 / 1000 + 8 * 3600
                    length = int(match[2]) / 1e6
                    if 0 < length <= _MAX_SECONDS and a < t and abs(t - a - length) <= 0.1:
                        freezes.append(dict(start=a, end=t, kind="freeze", source=src,
                                            evidence="解码器画面冻结，需核实前台与操作"))
                continue
            if match := _FOCUS.search(line):
                for key, (_, _, process) in list(pending.items()):
                    if process == match[1]:
                        del pending[key]
                continue
            event = _event(line)
            if not event:
                continue
            stream, family, value = event
            fields = line[18:].split(None, 4)
            if len(fields) < 4:
                continue
            key = fields[0], stream, family  # process and playback instance, not thread
            if value == b"BufferingStarted":
                if key not in pending or t - pending[key][0] > _MAX_SECONDS:
                    pending[key] = t, src, fields[3].partition(b"/")[2].partition(b"/")[0]
                continue
            previous = pending.pop(key, None)
            if not previous:
                continue
            a, left, _ = previous
            if not (0 < t - a <= _MAX_SECONDS) or (family != "notify" and t - a < 0.5):
                continue
            evidence = ("播放器缓冲开始与结束成对" if family != "enter"
                        else "缓冲状态进入与退出成对，需核实画面")
            if value != b"BufferingEnded":
                evidence = "缓冲后停止或出错，末端仅为截止点，恢复时间未知"
            pairs.append((key, dict(start=a, end=t, kind="buffer", source=f"{left}-{src}",
                                    evidence=evidence)))
        last = _time(line, year)

    # Explicit playback notifications take priority over internal enterbuffering changes.
    notified = {(key[:2], e["end"]) for key, e in pairs if key[2] == "notify"}
    candidates = [e for key, e in pairs if key[2] != "enter" or
                  not any(k == key[:2] and abs(t - e["end"]) < 0.25 for k, t in notified)]
    separate = [f for f in freezes if not any(
        e["start"] < f["end"] and e["end"] > f["start"] and abs(e["end"] - f["end"]) < 0.5
        for e in candidates)]
    # Multiple surfaces can signal the same interruption. Keep the full observed extent.
    merged = []
    for event in sorted(candidates + separate, key=lambda e: (e["start"], e["end"])):
        if merged and merged[-1]["kind"] == event["kind"] and merged[-1]["end"] > event["start"]:
            if event["end"] > merged[-1]["end"]:
                merged[-1]["source"] += "+" + event["source"]
                merged[-1]["end"] = event["end"]
        else:
            merged.append(event)
    return merged
