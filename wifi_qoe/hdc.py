"""Read WiFi measurements from an authorized USB target through the local hdc client."""
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .stream import STAMP, lag_event, wifi_qoe_level


_TOOLS = Path(__file__).resolve().parent / "work" / "hdc"
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_SERIAL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
# Only content patterns: hilog -e searches messages, not process names or tags.
_FILTER = ("SignalPoll,|AIWifiInfo:|AdaBoost|networkQoeChanged|OnConnectC|AfterApL|"
           "wlan0: (Event|State:|CTRL-)|WIFIPRO_QOE_SLOW|notify dps")
_MATCH = re.compile(rb"StaStateMachine: SignalPoll,bssid:|AIWifiInfo:txRate:|"
                    rb"AdaBoostPredict# Ada(_app)?,index:2,.*?\brssi:|"
                    rb"OnConnectChangedCallBack status:|AfterApLinkedprocess, Receive bssid=|"
                    rb"wlan0: (Event SCAN_STARTED|State: |CTRL-EVENT-(DIS)?CONNECTED)")
_ANSI = re.compile(rb"\x1b\[[0-9;]*m")
_CLOCK = re.compile(rb"^(?:\d{4}-)?(\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\d*")


def find_hdc() -> Path | None:
    """HDC_PATH can name the executable or the directory that contains it."""
    override = os.getenv("HDC_PATH", "").strip().strip('"')
    if override:
        path = Path(override).expanduser()
        if path.is_dir():
            path = path / "hdc.exe"
        # Do not fall through to a different SDK when an explicit path is invalid.
        if path.is_file() and (os.name != "nt" or path.suffix.lower() == ".exe"):
            return path.resolve()
        return None
    portable = _TOOLS / "hdc.exe"
    if portable.is_file():
        return portable
    if exe := shutil.which("hdc.exe" if os.name == "nt" else "hdc"):
        return Path(exe).resolve()
    roots = [Path(os.environ[k]) for k in (
        "DEVECO_SDK_HOME", "OHOS_SDK_HOME", "HARMONYOS_SDK_HOME", "DEVECO_HOME") if os.getenv(k)]
    roots += [Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "Huawei/DevEco Studio",
              Path.home() / "AppData/Local/OpenHarmony/Sdk", Path.home() / "AppData/Local/Huawei/Sdk",
              Path("D:/Tools/hdc"), Path("D:/Huawei/DevEco Studio"), Path("D:/DevEco Studio")]
    for root in roots:
        for loc in ("hdc.exe", "toolchains/hdc.exe", "sdk/default/openharmony/toolchains/hdc.exe",
                    "default/openharmony/toolchains/hdc.exe", "*/toolchains/hdc.exe"):
            for exe in root.glob(loc):
                if exe.is_file():
                    return exe.resolve()
    return None


def _target(exe, target):
    if not _SERIAL.fullmatch(target):
        raise ValueError("USB 设备标识无效，请刷新设备列表。")
    return [str(exe), "-t", target]


def _query(argv, action):
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, creationflags=_FLAGS, timeout=6)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{action}超时，请检查 USB 连接与手机授权。") from exc
    except OSError as exc:
        raise RuntimeError("无法运行 hdc，请检查 HDC_PATH 和工具包依赖。") from exc
    output = p.stdout.decode("utf-8", errors="replace")
    if p.returncode or re.search(r"\[fail\]|\[error\]|permission denied|not support|"
                                 r"unknown operation|not permitted|no permission|not allowed|not found|"
                                 r"device offline|failed to|unauthorized device", output, re.I):
        raise RuntimeError(f"{action}失败，请检查手机授权、连接和系统版本是否支持该操作。")
    return output


def targets(exe) -> list[str]:
    """Use USB targets only; do not pick the first of several phones."""
    output = _query([str(exe), "list", "targets", "-v"], "查询 USB 设备")
    found = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[1].lower() != "usb":
            continue
        if fields[2].lower() == "connected" and _SERIAL.fullmatch(fields[0]):
            found.append(fields[0])
    if not found and "unauthorized" in output.lower():
        raise RuntimeError("USB 设备未授权，请在手机上允许本机调试后刷新。")
    return list(dict.fromkeys(found))


def identity(exe, target) -> str:
    output = _query([*_target(exe, target), "shell", "id"], "确认设备权限")
    match = re.search(r"\buid=(\d+)(?:\(([\w.-]+)\))?", output)
    if not match:
        raise RuntimeError("未读到设备用户身份，请检查 USB 调试授权。")
    return "root" if match[1] == "0" else (match[2] or "shell")


def request_root(exe, target) -> None:
    """Only invoke on explicit user action. Verify identity again after reconnection."""
    _query([*_target(exe, target), "smode"], "请求调试 root")


def device_now(exe, target) -> datetime | None:
    argv = [*_target(exe, target), "shell", "date '+%Y-%m-%d %H:%M:%S'"]
    try:
        output = _query(argv, "查询设备时间")
        return datetime.strptime(output.strip().splitlines()[-1], "%Y-%m-%d %H:%M:%S")
    except (RuntimeError, ValueError, IndexError):
        return None


def normalize(line: bytes) -> bytes:
    """Normalize the timestamp to the same local millisecond format as file replay."""
    if b"\x1b" in line:
        line = _ANSI.sub(b"", line)
    line = line.lstrip()
    if len(line) > 18 and line[2:3] == b"-" and line[18:19].isspace():
        return line
    return _CLOCK.sub(rb"\1", line, count=1)


def relevant(line: bytes) -> bool:
    if not STAMP.match(line):
        return False
    if b"networkQoeChanged:" in line:
        return wifi_qoe_level(line) is not None
    return bool(_MATCH.search(line) or lag_event(line))


def start(exe, target, local_filter=False) -> subprocess.Popen[bytes]:
    # No local shell. A fixed command runs on the phone; never interpolate the target.
    # Avoid buffered grep on builds without --line-buffered by using hilog's own regex.
    command = "hilog -v time"
    if not local_filter:
        command = ("if grep --help 2>&1 | grep -q 'line-buffered'; then "
                   f"hilog -v time | grep --line-buffered -E '{_FILTER}'; "
                   f"else hilog -v time -e '{_FILTER}'; fi")
    argv = [*_target(exe, target), "shell", command]
    try:
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, creationflags=_FLAGS)
    except OSError as exc:
        raise RuntimeError("启动 hilog 失败，请检查 hdc 工具与所选设备。") from exc


def stop(proc):
    """Stop this one reader, never the shared hdc server."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
    if proc.stdout:
        proc.stdout.close()
