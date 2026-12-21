"""Check the three current-second ONNX models against the dashboard and package them."""
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import onnxruntime as ort
import torch

from wifi_qoe.field_trial import decision, has_packets, low_return, warming_up
from wifi_qoe.model import COMPACT, HERE
from wifi_qoe.outage import outage_hint
from wifi_qoe.predict import Predictor
from wifi_qoe.stream import FUSED
from .dataset import WINDOW, load
from .results.current.detect import Detector
from .trees import INDICES, dashboard_models


ROOT = Path(__file__).resolve().parent
CURRENT = ROOT / "results/current"
ARCHIVE = CURRENT.parent / "WiFi-field-v2.zip"


def verify(manifest):
    if tuple(manifest["fields"]) != COMPACT or manifest["window"] != WINDOW or manifest["compare"] != ">=":
        raise ValueError("输入顺序、窗口长度或阈值判定方式与看板不一致")
    data = load(bundled=True, feature_set="qoe")
    held = data.x[data.held]
    windows = np.ascontiguousarray(held[:, :, :len(COMPACT)])
    levels = [int(4 + bad) if valid else None for bad, valid in held[:, -1, -2:]]
    full = np.full((*windows.shape[:2], len(FUSED)), np.nan, dtype=np.float32)
    full[:, :, INDICES] = windows
    models = {"modern_tcn": Predictor(), **dashboard_models()}
    if models.keys() != manifest["models"].keys():
        raise ValueError("ONNX 模型清单与看板不一致")
    checks = {}
    for name, model in models.items():
        reference = np.array([model.score(w)[0] for w in full])
        base = model.thresholds[0]
        spec = manifest["models"][name]
        if spec["file"] != f"{name}_t0.onnx" or (CURRENT / spec["file"]).stat().st_size != spec["bytes"]:
            raise ValueError(f"{name} 文件名或大小与清单不一致")
        detector = Detector(name)
        if name == "modern_tcn":
            # The held-out sessions already contain history. Also check a fresh connection.
            cold = np.full_like(windows[0], np.nan)
            for count in (1, 2, 3):
                cold[-count] = 0
                result = detector.evaluate(cold, level=5)
                expected = (None, "warming") if count < 3 else (result["risk"] >= base, "model")
                if (result["stalled"], result["reason"]) != expected or result["assisted"]:
                    raise ValueError(f"ModernTCN 冷启动第 {count} 秒判定不一致")
        actual = []
        for w, level, score in zip(windows, levels, reference, strict=True):
            result = detector.evaluate(w, level=level)
            actual.append(result["risk"])
            expected = decision(name, score, base, level, has_packets(w, COMPACT),
                                outage_hint(w, COMPACT), low_return(w[-1], COMPACT), warming=warming_up(w))
            if (result["stalled"], result["threshold"], result["reason"]) != expected:
                raise ValueError(f"{name} 第 {len(actual)} 个留出窗口判定不一致")
        np.testing.assert_allclose(actual, reference, rtol=0, atol=2e-6)
        checks[name] = dict(max_absolute_error=float(np.abs(actual - reference).max()),
                            decision_mismatches=0)
        print(name, checks[name])
    return dict(holdout=len(windows), onnxruntime=ort.__version__, models=checks)


def export(work=HERE / "work"):
    manifest = json.loads((CURRENT / "manifest.json").read_text(encoding="utf-8"))
    result = verify(manifest)
    files = {"README.md": CURRENT / "README.md"}
    for name in ("detect.py", "manifest.json", "example.json"):
        files["current/" + name] = CURRENT / name
    for spec in manifest["models"].values():
        files["current/" + spec["file"]] = CURRENT / spec["file"]
    for name in ("__init__.py", "transforms.py"):
        files["wifi_models/" + name] = ROOT / name
    for name in ("__init__.py", "outage.py", "field_trial.py"):
        files["wifi_qoe/" + name] = HERE / name

    # Fixed metadata keeps the archive stable on repeated builds.
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, path in sorted(files.items()):
            archive.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    work.mkdir(parents=True, exist_ok=True)
    (work / "onnx-verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ARCHIVE.write_bytes(buf.getvalue())
    print(ARCHIVE)


if __name__ == "__main__":
    torch.set_num_threads(1)
    export()
