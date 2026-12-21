"""USB hilog monitor. Run with python -m wifi_qoe.live, or double-click WiFi-QoE.cmd."""
import argparse
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from . import hdc
from .field_trial import trial_frame
from .live_stream import demo, stream_phone
from .model import HERE
from .predict import Predictor
from .stream import qoe_slow, seconds


def device_key(target):
    return hashlib.sha256(target.encode()).hexdigest()[:12]


class Session:
    def __init__(self, mode, model, root, target=None, compare=False, output=None):
        self.mode, self.model, self.root, self.target = mode, model, root, target
        self.output = output
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.changed = threading.Condition(self.lock)
        self.revision = 0
        self.preview = None
        self.history = deque(maxlen=120)
        self.timings = deque(maxlen=120)
        self.devices = {}
        self.last, self.last_poll = None, None
        self.poll_stamp = None
        self.clock_offset = None
        self.baseline = []  # Device wall-clock milliseconds, [start, end). None = still stalled.
        self.info = dict(mode=mode, phase="connecting", note="正在检查连接…", route="",
                         identity="", hdc=False, quick=None, lines=0, polls=0, compare=compare)

    def _notify(self):
        self.revision += 1
        self.changed.notify_all()

    def update(self, **fields):
        with self.changed:
            self.info.update(fields)
            if "phase" in fields:
                self.preview = None
                self._notify()

    def activity(self, is_poll, stamp=None):
        with self.lock:
            self.info["lines"] += 1
            self.info["polls"] += int(is_poll)
            if stamp is not None:
                # Use the least delayed log sample. Buffered USB data must not rewind the clock.
                offset = stamp - time.monotonic()
                if self.clock_offset is None or offset > self.clock_offset:
                    self.clock_offset = offset

    def _can_mark(self):
        return (self.clock_offset is not None and not self.cancel.is_set()
                and self.info["phase"] in ("live", "demo") and bool(self.history))

    def mark_baseline(self, stalled):
        with self.changed:
            if not self._can_mark():
                raise ValueError("等待手机日志时间同步后再标注。")
            # Explicit target states make repeated requests from two tabs idempotent.
            if bool(self.baseline and self.baseline[-1][1] is None) == stalled:
                return
            at = round((time.monotonic() + self.clock_offset) * 1000)
            if stalled:
                self.baseline.append((at, None))
            else:
                start = self.baseline[-1][0]
                self.baseline[-1] = (start, max(start + 1, at))
            self._notify()

    def quick(self, at, ts, bps, pps, status):
        with self.changed:
            self.last_poll = time.monotonic()
            # A valid 100 ms poll is followed by its score. Avoid flashing a blank between the two.
            if bps is None:
                self.preview = None
            interval = (round((ts - self.poll_stamp) * 1000)
                        if ts is not None and self.poll_stamp is not None and ts > self.poll_stamp else None)
            self.poll_stamp = ts
            self.info["quick"] = dict(at=at[6:], status=status, interval=interval,
                                      pps=round(pps) if pps is not None else None)
            self._notify()

    def publish(self, row):
        with self.changed:
            # A browser refresh can span multiple polls. Preserve each call, including .000 polls.
            if row.get("infer_ms") is not None:
                self.timings.append((row["time"], row.get("poll_ms"), row["infer_ms"]))
            # Poll-time scores never advance the settled clock, history or alarms.
            if row.get("provisional"):
                self.preview = row
                self._notify()
                return
            self.preview = None
            self.last = time.monotonic()
            if "active_window" in row:
                row = dict(row, field_trial=trial_frame(row, self.model.thresholds[0], row.get("report")))
            if self.baseline:
                # A short stall inside one second still counts. Never label the time before the first click.
                t = int(seconds(row["time"])) * 1000
                for start, end in reversed(self.baseline):
                    if start < t + 1000:
                        row = dict(row, manual=end is None or end > t)
                        break
            self.history.append(row)
            self._notify()
            if self.mode == "usb":
                self.info["phase"] = "live"
                if row["state"] == "unknown":
                    self.info["note"] = ("收到轮询但无法确认主接口，请检查连接回调和 AIWifiInfo。"
                                         if self.info["polls"] else "等待 wlan0 轮询，请确认手机已连接 WiFi。")
                else:
                    self.info["note"] = "主接口已断开。" if row["state"] == "down" else "正在接收手机日志。"
        if self.output is not None:
            try:
                decision = qoe_slow(row.get("report"), row.get("lag"))
                print(f"{row['time']} QOE_SLOW={decision}", file=self.output, flush=True)
            except (OSError, ValueError):
                self.output = None  # A closed output pipe must not stop the monitor.

    def snapshot(self, after=None):
        with self.changed:
            # Wake the USB dashboard on either a poll or a completed model frame.
            if after is not None and self.mode == "usb" and self.info["phase"] == "live":
                self.changed.wait_for(lambda: str(self.revision) != after or self.cancel.is_set(), timeout=1)
            now = time.monotonic()
            age = None if self.last is None else round(now-self.last, 1)
            poll_age = None if self.last_poll is None else round(now-self.last_poll, 1)
            status = dict(self.info, devices=[dict(key=k, label="USB · …"+d[-5:])
                                              for k, d in self.devices.items()],
                          selected=device_key(self.target) if self.target else "",
                          age=age, poll_age=poll_age, rows=list(self.history), timings=list(self.timings),
                          baseline=list(self.baseline), can_mark=self._can_mark(),
                          revision=self.revision,
                          thresholds=self.model.thresholds.tolist())
            if self.mode == "usb" and status["phase"] == "live" and (
                    age is None or age > 4 or poll_age is None or poll_age > 4.5):
                message = ("收到轮询但无法确认 wlan0，等待主接口连接记录。"
                           if poll_age is None and status["polls"]
                           else "没有新鲜的主接口数据，暂停判断。请检查 WiFi 和日志权限。")
                status.update(phase="stale", note=message)
            status["preview"] = self.preview if status["phase"] == "live" and not self.cancel.is_set() else None
            return status

    def usb(self, root_requested):
        while not self.cancel.is_set():
            exe = hdc.find_hdc()
            self.update(hdc=bool(exe))
            if not exe:
                self.update(phase="waiting", note="未找到 hdc。请设置 HDC_PATH 后重启，或使用日志演示。")
                self.cancel.wait(3)
                continue
            try:
                available = hdc.targets(exe)
                with self.lock:
                    self.devices = {device_key(t): t for t in available}
                    if self.target is None and len(available) == 1:
                        self.target = available[0]
                if self.target not in available:
                    if root_requested:
                        raise RuntimeError("所选设备不在线，未请求 root。")
                    message = ("已发现多台设备，请选择一台并开始监听。" if self.target is None and available
                               else "等待所选手机重新连接，或选择其他设备。" if available
                               else "请用数据线连接手机，在手机上允许 USB 调试。")
                    self.update(phase="waiting", note=message, route="", identity="")
                    self.cancel.wait(2)
                    continue
                target = self.target
                self.update(phase="connecting", note="正在确认手机权限和设备时间。")
                user = hdc.identity(exe, target)
                if root_requested and user != "root":
                    if self.cancel.is_set():
                        return
                    self.update(note="正在请求调试 root，等待设备服务重连…")
                    hdc.request_root(exe, target)
                    for _ in range(10):
                        if self.cancel.wait(1):
                            return
                        try:
                            if target in hdc.targets(exe) and hdc.identity(exe, target) == "root":
                                user = "root"
                                break
                        except RuntimeError:
                            continue
                    if user != "root":
                        raise RuntimeError("设备未授予 root。可点击开始监听，用现有权限重试。")
                root_requested = False
                if self.cancel.is_set():
                    return
                with self.lock:
                    self.info.update(identity=user, quick=None, lines=0, polls=0)
                    self.history.clear()
                    self.timings.clear()
                    self.last = self.last_poll = self.poll_stamp = None
                stream_phone(exe, target, self.model, self.cancel, self.update,
                             self.publish, self.activity, self.quick)
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                if self.cancel.is_set():
                    return
                self.update(phase="error", note=str(exc) if isinstance(exc, RuntimeError)
                            else "设备连接异常，请检查 USB 和调试权限。", identity="", route="")
                if root_requested:
                    return  # Never retry a privilege request automatically.
                self.cancel.wait(3)

    def run(self, request_root, resume=None):
        try:
            torch.set_num_threads(1)
            if self.mode == "demo":
                demo(self.root, self.model, self.cancel, self.update, self.publish,
                     self.activity, self.quick, resume, self.info["compare"])
            elif self.mode == "usb":
                self.usb(request_root)
        except Exception as exc:
            self.update(phase="error", note=("演示日志不可用，请检查上网慢日志目录。" if self.mode == "demo"
                                           else "监听已中止，请重新连接。") + f"（{type(exc).__name__}）")


class Monitor:
    """Run one HDC session at a time and bind root requests to an enumerated target."""

    def __init__(self, model, root, output=None):
        self.model, self.root = model, root
        self.output = output
        self.lock = threading.Lock()
        self.worker = None
        self.session = Session("stop", model, root)
        self.session.update(phase="stopped", note="尚未开始监听。")

    def command(self, action, key=""):
        if action not in ("usb", "demo", "compare", "stop", "root", "unplug", "replug", "stall", "recover"):
            raise ValueError("未知操作")
        with self.lock:
            old = self.session
            if action in ("stall", "recover"):
                old.mark_baseline(action == "stall")
                return
            with old.lock:
                target = old.devices.get(key) if action in ("root", "usb") else None
                if action in ("unplug", "replug") and old.mode != "demo":
                    raise ValueError("仅模拟手机支持模拟拔线。")
                resume = (int(seconds(old.history[-1]["time"])) + 2
                          if action == "replug" and old.history else None)
                if action == "root" and (not target or old.mode != "usb" or old.target != target):
                    raise ValueError("请先连接并选中要申请调试 root 的手机。")
                if action == "usb" and key and not target:
                    raise ValueError("设备列表有变化，请重新选择。")
            old.cancel.set()
            if self.worker:
                self.worker.join(timeout=8)
                if self.worker.is_alive():
                    raise ValueError("正在退出上次连接，请稍后重试。")
            if action == "unplug":
                old.update(phase="unplugged", note="模拟 USB 已断开，已清除当前判断。点击模拟重连继续。", quick=None, identity="")
                return
            compare = action == "compare" or (action == "replug" and old.info["compare"])
            if action in ("replug", "compare"):
                action = "demo"
            if action == "stop":
                old.update(phase="stopped", note="已停止监听。保留图表供复核。", quick=None, identity="")
                return
            self.session = Session("usb" if action == "root" else action, self.model, self.root, target, compare,
                                   output=self.output)
            self.worker = threading.Thread(target=self.session.run, args=(action == "root", resume), daemon=True)
            self.worker.start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, mime="application/json"):
        payload = body.encode() if isinstance(body, str) else json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except OSError:
            pass

    def authorized(self):
        return (self.headers.get("Host") == self.server.host and
                self.headers.get("X-QoE") == self.server.token)

    def do_GET(self):
        if self.path == "/favicon.ico" and self.headers.get("Host") == self.server.host:
            return self.reply(204, "", "image/x-icon")
        if self.path == "/" and self.headers.get("Host") == self.server.host:
            return self.reply(200, self.server.page, "text/html")
        if self.path == "/state" and self.authorized():
            self.server.last_seen = time.monotonic()
            return self.reply(200, self.server.monitor.session.snapshot(self.headers.get("X-After")))
        self.reply(404, {})

    def do_POST(self):
        if (self.path != "/control" or not self.authorized()
                or self.headers.get("Origin") != "http://" + self.server.host):
            return self.reply(403, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n < 512:
                raise ValueError("无效请求")
            cmd = json.loads(self.rfile.read(n))
            self.server.monitor.command(cmd["action"], cmd.get("key", ""))
        except (ValueError, KeyError, TypeError) as exc:
            return self.reply(400, {"error": str(exc)})
        self.reply(200, {"ok": True})


def make_server(monitor, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.token = secrets.token_hex(24)
    server.page = (HERE / "live.html").read_text(encoding="utf-8").replace("{{TOKEN}}", server.token)
    server.monitor = monitor
    server.last_seen = time.monotonic()
    server.timeout = 0.5
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mock", "--demo", action="store_true", help="启动模拟手机，不连接实际设备（默认）")
    source.add_argument("--usb", action="store_true", help="直接启动 USB 真机监听")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--root", type=Path, default=HERE.parent / "上网慢日志")
    args = parser.parse_args()
    torch.set_num_threads(1)
    monitor = Monitor(Predictor(), args.root, output=sys.stdout)
    with make_server(monitor, args.port) as server:
        url = "http://" + server.host + "/"
        print(f"WiFi QoE 实时面板  {url}\n按 Ctrl+C 退出。关闭页面 90 秒后会自动停止。", flush=True)
        try:
            monitor.command("usb" if args.usb else "demo")
            if not args.no_browser:
                webbrowser.open(url)
            while time.monotonic()-server.last_seen < 90:
                server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            monitor.command("stop")


if __name__ == "__main__":
    main()
