"""HDC input, device-clock alignment and the same one-second model used for replay."""
import queue
import threading
import time
from collections import deque
from copy import deepcopy
from datetime import datetime
from math import expm1

from wifi_models.trees import dashboard_models
from . import hdc
from .adaptive import History
from .data import cases, device_path, intervals
from .fast import ImmediateRx
from .field_trial import decision, has_packets, low_return, warming_up
from .model import window_rows
from .predict import timed_score
from .stream import FUSED, FeatureState, buckets, features, file_streams, observed_features, qoe_slow, seconds, wall


class FilterUnavailable(RuntimeError):
    """The device did not stream the selected records. Retry filtering on the PC."""


def device_lines(lines, start, stop, local, activity, simulated=False):
    """Read one USB stream. No unfiltered lines are stored in the queue or on disk."""
    selected = queue.Queue(maxsize=256)
    started = time.monotonic()
    finished = threading.Event()

    def receive():
        try:
            for line in lines:
                if stop.is_set():
                    break
                line = hdc.normalize(line)
                if not hdc.relevant(line):
                    continue
                try:
                    selected.put_nowait(line)
                except queue.Full:
                    # Prefer current measurements to a backlog of buffered USB data.
                    try:
                        selected.get_nowait()
                    except queue.Empty:
                        pass
                    selected.put_nowait(line)
        except (OSError, ValueError):
            pass
        finally:
            finished.set()

    reader = threading.Thread(target=receive, daemon=True)
    reader.start()
    previous = poll = None
    last_match = started
    last_stamp = start
    while not stop.is_set():
        try:
            line = selected.get(timeout=0.12)
        except queue.Empty:
            line = None
        if stop.is_set():
            break
        now = time.monotonic()
        expected = start + now - started
        # date on a device without a fractional part can be up to one second behind.
        if now - (poll or started) > 9 and not local and not simulated:
            raise FilterUnavailable("等待实时轮询超时，切换到电脑端筛选。")
        if now - last_match > 18 and not simulated:
            raise RuntimeError("没有收到实时 WiFi 日志，请检查 USB、系统权限和手机时间。")
        if line is None:
            if finished.is_set():
                if simulated:
                    return
                if not local:
                    raise FilterUnavailable("手机端筛选结束，切换到电脑端筛选。")
                raise RuntimeError("日志流已断开，检查 USB、调试权限及 hilog 支持。")
            # Account for USB forwarding delay before closing a quiet second.
            idle = now - last_match
            if previous is not None and idle < 6 and min(expected, last_stamp + idle) >= previous + 1.25:
                previous += 1
                yield (wall(previous)[5:] + ".000 tick\n").encode("ascii")
            continue
        try:
            stamp = seconds(f"{wall(start)[:4]}-{line[:18].decode('ascii')}")
        except ValueError:
            continue
        if not -3 <= expected - stamp <= 3 and not (simulated and start - 30 <= stamp < start):
            continue
        t = int(stamp)
        if previous is not None:
            if t < previous:
                continue
            if 1 < t - previous <= 5:
                for missing in range(previous + 1, t):
                    yield (wall(missing)[5:] + ".000 tick\n").encode("ascii")
        previous, last_match, last_stamp = t, now, stamp
        is_poll = b"StaStateMachine: SignalPoll,bssid:" in line
        if is_poll:
            poll = now
        activity(is_poll, stamp)
        yield line


def frames(observations, model, start=None, end=None, history=None, *, adaptive=False):
    """Use the saved cutoffs. Only an explicit historical comparison changes them."""
    if history is None:
        history = History()
    trees = dashboard_models()
    window = model.config["window"]
    length = max(window, *(m.window for m in trees.values()))
    for t, full, down in window_rows(observations, length):
        if end is not None and t >= end:
            break
        if start is not None and t < start:
            continue
        x = full[-window:] if full is not None else None
        if adaptive:
            cuts = history.cuts(model.thresholds, t, x, down)
        else:
            # Tree outage detection needs the consecutive samples since the last reset.
            history.observe(t, x, down)
            cuts = model.thresholds
        item = dict(time=wall(t), state="down" if down else "unknown", score=None, future=None, infer_ms=None)
        if x is not None and not down:
            # Keep the original scores and the optional decision separate.
            item["active_window"] = has_packets(full, FUSED)
            item["low_return"] = low_return(full[-1], FUSED)
            if history.has_outage(full):
                item["outage_hint"] = True
            item["trees"] = {name: tree.decision(full) for name, tree in trees.items()}
            v = dict(zip(FUSED, x[-1]))
            scores, infer_ms = timed_score(model, x)
            score, future = scores
            fixed_bad, _, _ = decision("modern_tcn", score, model.thresholds[0], None,
                                       item["active_window"], item.get("outage_hint", False),
                                       item["low_return"], warming=warming_up(x))
            fixed_forecast = bool(future >= model.thresholds[1])
            if adaptive:
                state, forecast, held = history.decide(x, scores, cuts)
            else:
                state = "warming" if fixed_bad is None else "bad" if fixed_bad else "good"
                forecast, held = fixed_bad is not None and fixed_forecast, False
            item.update(state=state, held=held, infer_ms=infer_ms,
                        adaptive_ready=history.ready, fixed_bad=fixed_bad, fixed_forecast=fixed_forecast,
                        threshold=round(float(cuts[0]), 6), future_threshold=round(float(cuts[1]), 6),
                        score=round(float(score), 6), future=round(float(future), 6),
                        forecast=forecast,
                        signal=int(v["rssi"]), load=int(v["load"]), age=int(v["poll_age"]),
                        scan=bool(v["scan"]), change=bool(v["wpa"]),
                        rx=round(expm1(v["rx"])) if v["has_delta"] else None,
                        tx=round(expm1(v["tx"])) if v["has_delta"] else None,
                        pps=round(expm1(v["rx_pps"])) if v["has_delta"] else None,
                        rtt=round(expm1(v["rtt"])) if v["rtt"] else None,
                        app=round(expm1(v["app_rtt"])) if v["app_rtt"] else None)
        yield item


def compared_frames(rows, model, history, *, state=None, recent=None, start=None, end=None):
    """Attach only the native result emitted in the same closed second."""
    evidence = {}

    def closed():
        nonlocal evidence
        for row, bucket in observed_features(rows, state=state, on_disconnect=history.reset):
            if recent is not None:
                recent.append(row)
            evidence = {key: bucket[key] for key in ("qoe", "report", "lag", "slow_events") if key in bucket}
            yield row

    for item in frames(closed(), model, start, end, history):
        item.update(evidence)
        item["qoe_slow"] = qoe_slow(item.get("report"), item.get("lag"))
        yield item


def phone_frames(raw, year, model, stop, publish, quick):
    """Score a fresh main-interface delta on arrival, then reconcile at second end."""
    rx = ImmediateRx(quick)
    state = FeatureState()
    history = History()
    recent = deque(maxlen=max(model.config["window"], *(m.window for m in dashboard_models().values())) - 1)

    def signal(t, line, bucket):
        before = rx.latest
        rx(t, line, bucket)
        # At high cadence preview each new poll using a rolling one-second delta.
        if (stop.is_set() or rx.baseline is None or rx.latest == before
                or (not rx.frequent and rx.previous != before)
                or rx.previous != state.previous or state.last_poll != t - 1):
            return
        poll = bucket["polls"][-1]
        if not 0.75 <= poll[1] - rx.baseline[1] <= 1.5:
            return
        # Only the closed second may advance counters, model windows or calibration.
        partial = dict(bucket, polls=[poll[:4]], down=False)
        snapshot = deepcopy(state)
        snapshot.previous = rx.baseline
        row = snapshot.update(t, partial)
        if not row[1][FUSED.index("has_delta")]:
            return
        item = next(frames([*recent, row], model, start=t, history=deepcopy(history)))
        item.pop("outage_hint", None)  # Only whole seconds count towards the six-second run.
        item["provisional"] = True
        item["poll_ms"] = round((poll[1] - t) * 1000)
        publish(item)

    rows = buckets([(raw, year)], "hilog", on_signal=signal)
    for item in compared_frames(rows, model, history, state=state, recent=recent):
        if stop.is_set():
            return
        publish(item)


def stream_phone(exe, target, model, stop, update, publish, activity, quick):
    for local in (False, True):
        if stop.is_set():
            return
        clock = hdc.device_now(exe, target)
        reference = clock or datetime.now()
        proc = hdc.start(exe, target, local_filter=local)
        try:
            update(phase="listening", route="电脑端筛选" if local else "手机端筛选",
                   note="已启动 hilog，等待主接口轮询。" if clock else "设备时间不可读，暂用电脑时间，请确保时钟一致。")
            raw = device_lines(proc.stdout, seconds(reference.isoformat(" ")), stop, local, activity)
            phone_frames(raw, reference.year, model, stop, publish, quick)
            return
        except FilterUnavailable as error:
            update(phase="connecting", note=str(error))
        finally:
            hdc.stop(proc)


def demo(root, model, stop, update, publish, activity, quick, resume=None, compare=False):
    """Pace original hilog bytes through the same receiver and parser as USB."""
    labels = cases()["taobao_w1"] if compare else cases("holdout.csv")["ecnu_roam_pm_video"]
    title = "淘宝直播 · 窗口 1" if compare else "华师大 Mate90 PM 漫游直播"
    path = device_path(root, labels[0]["path"]) / "hilog"
    events, ignored = intervals(labels, "high"), intervals(labels, "ignore")
    first = int(events[0][0]) - 6
    end = int(seconds(labels[0]["window_end"]))
    if resume and first < resume < end - 2:
        first = resume
    year = int(labels[0]["window_start"][:4])
    update(phase="demo", route="模拟 USB · 原速", identity="模拟 root",
           note=f"模拟手机 · {title}。输入来自历史 hilog，模型由本机实时计算。")
    base = time.monotonic()

    def simulated_stdout():
        for f, y in file_streams(path, "hilog.*.txt"):
            for line in f:
                if stop.is_set():
                    return
                if not hdc.relevant(line):
                    continue
                ts = seconds(f"{y}-{line[:18].decode('ascii')}")
                if ts < first - 30:
                    continue
                if ts >= end:
                    return
                if stop.wait(max(0, base + (ts-first) - time.monotonic())):
                    return
                yield line

    raw = device_lines(simulated_stdout(), first, stop, False, activity, simulated=True)
    rows = buckets([(raw, year)], "hilog", on_signal=ImmediateRx(quick))
    # Pre-roll fills the same model window as offline playback.
    start = int(seconds(labels[0]["window_start"]))
    for item in compared_frames(rows, model, History(), start=start, end=end):
        if stop.is_set():
            return
        t = int(seconds(item["time"]))
        if t < first:
            continue
        item["truth"] = ("卡顿" if any(t+1 > a and t < b for a, b in events) else
                         "已排除" if any(t+1 > a and t < b for a, b in ignored) else "未标卡顿")
        publish(item)
    if not stop.is_set():
        update(phase="done", note="模拟结束。可重新播放，或切换至 USB 真机。")
