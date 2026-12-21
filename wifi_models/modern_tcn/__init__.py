"""Use the existing 15-second ModernTCN classifier without copying its backbone."""
import torch
from torch import nn

from wifi_qoe.model import COMPACT, HERE, TRIALS, classifier, normalize
from wifi_qoe.stream import FUSED


class TimeFirst(nn.Module):
    def __init__(self, n_features, window):
        super().__init__()
        self.net = classifier(dict(TRIALS[2], window=window), n_features)

    def forward(self, x):
        return self.net(x.transpose(1, 2).contiguous())


def keep_current(net):
    """Drop the forecast row without reinitializing t0 or consuming random numbers."""
    head = net.head_class
    head.weight = nn.Parameter(head.weight[:1].detach().clone())
    head.bias = nn.Parameter(head.bias[:1].detach().clone())
    head.out_features = net.class_num = 1


def build(n_features, window, *, current_only=False):
    model = TimeFirst(n_features, window)
    if current_only:
        keep_current(model.net)
    return model


@torch.inference_mode()
def frozen_scores(windows):
    """Read the repository checkpoint separately, only for a compatible holdout."""
    from wifi_qoe.predict import Predictor

    if not (HERE / "results/hilog.pt").is_file():
        return None
    predictor = Predictor("hilog")
    fields = tuple(FUSED[i] for i in predictor.indices)
    if fields != COMPACT or predictor.config["window"] != windows.shape[1]:
        return None
    x = normalize(torch.from_numpy(windows), predictor.mean, predictor.scale, predictor.config)
    p = predictor.model(x.transpose(1, 2).contiguous()).sigmoid().numpy()
    return p, predictor.thresholds
