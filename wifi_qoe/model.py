"""Small two-output ModernTCN classifier. All windows end at the observation time."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .stream import FUSED, HILOG

HERE = Path(__file__).resolve().parent
MODERN_TCN = HERE.parent / "wifi_models" / "modern_tcn"
sys.path.insert(0, str(MODERN_TCN / "ModernTCN-classification"))
from models.ModernTCN import ModernTCN
sys.path.pop(0)

HORIZONS = (0, 3)
# Compare short / long history and a subset less sensitive to site-specific RF levels.
TRIALS = (
    dict(window=5, width=4, kernel=5, lr=0.003, inputs="compact"),
    dict(window=10, width=4, kernel=7, lr=0.002, inputs="all"),
    dict(window=15, width=8, kernel=9, lr=0.001, inputs="compact"),
    dict(window=8, width=4, kernel=7, lr=0.002, inputs="relative"),
)
COMPACT = ("ul_delay", "rx", "tx", "rx_pps", "tx_pps", "tx_fail", "has_delta",
           "rx_drop", "rtt", "app_rtt", "has_rtt", "scan", "wpa", "disconnect", "poll_age")


def columns(trial, mode):
    names = HILOG if trial["inputs"] == "all" else COMPACT
    if mode == "framework":
        return tuple(k for k in names if k not in ("ppdu", "has_ppdu", "rtt", "app_rtt", "has_rtt"))
    return names + (FUSED[len(HILOG):] if mode == "fused" else ())


def classifier(config, n):
    d = config["width"]
    model = ModernTCN(task_name="classification", patch_size=1, patch_stride=1, stem_ratio=1,
                      downsample_ratio=2, ffn_ratio=2, num_blocks=[1], large_size=[config["kernel"]],
                      small_size=[3], dims=[d], dw_dims=[d], nvars=n, c_in=(n,), revin=False,
                      seq_len=config["window"], class_drop=0.3, class_num=len(HORIZONS))
    model.head = nn.Identity()  # forecasting head is unused in the classification path
    return model


def normalize(x, mean, scale, config):
    z = ((x - mean) / scale).clamp(-4, 4)
    if config["inputs"] == "relative":
        # Center delay and traffic channels within this past-only window.
        z = torch.cat((z[:, :, :5] - z[:, :, :5].nanmean(dim=1, keepdim=True),
                       z[:, :, 5:]), dim=2)
    return torch.nan_to_num(z)


def window_rows(rows, length):
    """Match online cold start and reset, even if recording files skip hours."""
    from collections import deque
    history = deque(maxlen=length)
    previous = None
    for t, x, down in rows:
        if previous is None or previous + 1 != t or x is None:
            history.clear()
        previous = t
        if x is None:
            yield t, None, down
            continue
        history.append(x)
        a = np.full((length, len(x)), np.nan, dtype=np.float32)
        a[-len(history):] = history
        yield t, a, down
