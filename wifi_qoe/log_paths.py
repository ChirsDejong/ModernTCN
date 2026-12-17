"""Resolve the bundled, de-identified excerpts only for playback and review."""
import json
from pathlib import Path


DEMO = Path(__file__).resolve().parent / "demo_logs"
ORIGINAL = DEMO.parent.parent / "上网慢日志"


def replay_root(root):
    """A custom root is never silently replaced or mixed with bundled data."""
    root = Path(root).resolve()
    if (root == ORIGINAL and (DEMO / "index.json").is_file()
            and not any(p.parent.name == "hilog" for p in root.rglob("hilog.*.txt"))):
        return DEMO
    return root


def matching_devices(root, pattern):
    """Map the original CSV path pattern to an anonymous device directory."""
    if root != DEMO:
        return list(root.glob(pattern))
    index = json.loads((root / "index.json").read_text(encoding="utf-8-sig"))
    folder = index["devices"].get(pattern)
    if folder is None:
        return []
    device = (root / folder).resolve()
    if device.parent != root:
        raise ValueError("演示索引包含越界目录")
    return [device] if (device / "hilog").is_dir() else []
