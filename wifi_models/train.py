"""Shared folds, training-only scaling, and independent labels for the two horizons."""
import importlib
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from wifi_qoe.model import COMPACT, HORIZONS, normalize
from .dataset import WINDOW

NEURAL = ("modern_tcn",)
CLASSICAL = ("hist_gbdt", "catboost")
METHODS = NEURAL + CLASSICAL


def folds(data):
    dev = ~data.held
    for site in np.unique(data.group[dev]):
        test = dev & (data.group == site)
        yield np.flatnonzero(dev & ~test), np.flatnonzero(test), False
    yield np.flatnonzero(dev), np.flatnonzero(data.held), True


def pos_weight(labels):
    pos, neg = (labels == 1).sum(0), (labels == 0).sum(0)
    if np.any((pos == 0) | (neg == 0)):
        raise ValueError("训练折的每个预测目标都需要正负样本，请检查场景分组和标签")
    return np.sqrt(neg / pos).astype(np.float32)


def loss(logits, target, weight):
    values = F.binary_cross_entropy_with_logits(logits, target.clamp_min(0),
                                                 pos_weight=weight, reduction="none")
    return values[target >= 0].mean()


def neural(module, x, y, test, seed, epochs, device):
    torch.manual_seed(seed)
    kwargs = {"current_only": True} if y.shape[1] == 1 else {}
    model = module.build(x.shape[-1], WINDOW, **kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    weight = torch.tensor(pos_weight(y), device=device)
    x, y = x.to(device), torch.from_numpy(y).to(device)
    constrain = getattr(module, "constrain_gradients", None)
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss(model(x[batch]), y[batch], weight).backward()
            if constrain:
                constrain(model)
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        p = torch.cat([model(chunk.to(device)).sigmoid().cpu() for chunk in test.split(512)])
    return p.numpy(), model.cpu().state_dict()


def tabular(module, x, y, test, seed):
    from .transforms import summary
    transform = getattr(module, "transform", summary)(seed)
    a = transform.fit_transform(x.numpy())
    b = transform.transform(test.numpy())
    estimators, predictions = [], []
    for j, weight in enumerate(pos_weight(y)):
        valid = y[:, j] >= 0
        target = y[valid, j]
        estimator = module.build(seed)
        estimator.fit(a[valid], target, sample_weight=np.where(target == 1, weight, 1.0))
        estimators.append(estimator)
        predictions.append(estimator.predict_proba(b)[:, 1])
    return np.column_stack(predictions), (transform, estimators)


def fit(data, method, seed, epochs, device):
    """Return out-of-group development scores, independent holdout scores and the refit."""
    module = importlib.import_module(f"wifi_models.{method}")
    x = torch.from_numpy(data.x)
    scores = np.full(data.y.shape, np.nan, dtype=np.float64)
    for tr, te, final in folds(data):
        raw = x[tr, -1]
        mean, scale = raw.mean(0), raw.std(0).clamp_min(0.05)
        train = normalize(x[tr], mean, scale, {"inputs": "compact"})
        test = normalize(x[te], mean, scale, {"inputs": "compact"})
        if method in NEURAL:
            pred, state = neural(module, train, data.y[tr], test, seed, epochs, device)
        else:
            pred, state = tabular(module, train, data.y[tr], test, seed)
        if pred.shape != (len(te), scores.shape[1]) or not np.isfinite(pred).all():
            raise ValueError(f"{method} 返回无效风险分")
        scores[te] = pred
        if final:
            checkpoint = dict(method=method, seed=seed, fields=data.fields, horizons=HORIZONS[:scores.shape[1]],
                              window=WINDOW, mean=mean, scale=scale, state=state)
    return scores, checkpoint


def save(folder, checkpoint):
    if checkpoint["method"] in NEURAL:
        torch.save(checkpoint, folder / "model.pt")
    else:
        joblib.dump(checkpoint, folder / "model.joblib", compress=1)


@torch.inference_mode()
def predict_windows(path, windows, *, fields=COMPACT):
    """Score unscaled windows in the saved field order. Only load trusted files."""
    path = Path(path)
    c = (torch.load(path, map_location="cpu", weights_only=True) if path.suffix == ".pt"
         else joblib.load(path))
    x = torch.as_tensor(windows, dtype=torch.float32)
    if x.ndim != 3 or x.shape[1:] != (c["window"], len(c["fields"])) or tuple(c["fields"]) != tuple(fields):
        raise ValueError("窗口尺寸和字段顺序必须与训练配置一致")
    z = normalize(x, c["mean"], c["scale"], {"inputs": "compact"})
    if c["method"] in NEURAL:
        kwargs = {"current_only": True} if c["horizons"] == (0,) else {}
        model = importlib.import_module("wifi_models." + c["method"]).build(len(fields), c["window"], **kwargs)
        model.load_state_dict(c["state"])
        p = model.eval()(z).sigmoid().numpy()
    else:
        transform, estimators = c["state"]
        a = transform.transform(z.numpy())
        p = np.column_stack([m.predict_proba(a)[:, 1] for m in estimators])
    return p, p >= c["thresholds"]


def false_alarm_cut(negatives):
    """At most 5% of negatives may pass. Never split a group of tied scores."""
    ordered = np.sort(negatives)
    if not len(ordered):
        raise ValueError("缺少可用于阈值标定的正常秒")
    boundary = ordered[-1 - len(ordered) // 20]
    return float(np.nextafter(boundary, np.inf, dtype=np.result_type(ordered, np.float32)))


def thresholds(data, scores):
    """Cap false alarms on pooled out-of-group negatives, never on holdout labels."""
    cuts = []
    for j in range(scores.shape[1]):
        negatives = (~data.held) & (data.y[:, j] == 0)
        if j:
            negatives &= data.y[:, 0] == 0
        cuts.append(false_alarm_cut(scores[negatives, j]))
    return cuts


def experiment(data, method, seed, epochs, device, output):
    """Each trial has its own directory. Store only the final refit, never fold weights."""
    folder = output / method / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    scores, checkpoint = fit(data, method, seed, epochs, device)
    checkpoint["thresholds"] = thresholds(data, scores)
    save(folder, checkpoint)
    np.save(folder / "scores.npy", scores)
    return scores
