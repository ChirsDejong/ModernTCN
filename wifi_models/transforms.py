"""Statistical and channels-first views of the exact same normalized windows."""
import numpy as np


def statistics(x):
    # Use the training reduction order even for transposed or column-selected inputs.
    x = np.ascontiguousarray(x)
    parts = [x[:, -1], x[:, -3:].mean(1) - x[:, :-3].mean(1)]
    for length in (3, 5, 15):
        v = x[:, -length:]
        parts.extend([v.mean(1), v.std(1), v.min(1), v.max(1)])
    return np.hstack(parts)


def summary(seed):
    from sklearn.preprocessing import FunctionTransformer
    return FunctionTransformer(statistics)


def channels_first(x):
    return x.transpose(0, 2, 1).copy()
