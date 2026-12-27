import numpy as np

from pcm_vectorizer_v12 import FEATURE_NAMES

THEORETICAL_RANGES = np.array([
    [1.0, 20.0],
    [1e5, 1e8],
    [1.0, 16.0],
    [1e5, 1e8],
    [0.0, 10.0],
    [1.0, 10.0],
    [0.0, 1.0],
    [0.0, 30.0],
    [0.0, 30.0],
    [0.0, 10000.0],
    [0.0, 20.0],
    [0.0, 1e5],
    [0.0, 5.0],
    [0.0, 100.0],
    [1.0, 30.0],
    [0.0, 50.0],
    [0.0, 1.0],
    [0.0, 10.0],
    [0.0, 10.0],
    [0.0, 20.0],
    [0.0, 10.0],
    [0.0, 1.0],
    [0.0, 10.0],
    [0.0, 1.0],
    [1.0, 10.0],
    [0.0, 1.0],
    [1.0, 20.0],
    [0.0, 20.0],
    [1.0, 25.0],
    [0.0, 10.0],
    [0.0, 3.0],
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 50.0],
    [0.0, 20.0],
    [0.0, 50.0],
    [0.0, 100.0],
    [0.0, 50.0],
    [0.0, 50.0],
    [0.0, 20.0],
    [0.0, 200.0],
    [0.0, 200.0],
    [0.0, 30.0],
    [0.0, 10.0],
    [0.0, 50.0],
    [0.0, 50.0],
    [0.0, 1e11],
    [0.0, 1e11],
    [0.0, 1e3],
    [0.0, 1.0],
    [0.0, 20.0],
    [0.0, 100.0],
    [0.0, 1e11],
    [0.0, 1e11],
    [0.0, 1.0],
    [0.0, 10.0],
], dtype=float)

assert THEORETICAL_RANGES.shape[0] == len(FEATURE_NAMES)

LOG1P_INDICES = {1, 3, 6, 9, 11, 47, 48, 49, 53, 54}


def apply_log1p(X: np.ndarray) -> np.ndarray:
    X_out = X.copy()
    for idx in LOG1P_INDICES:
        if idx < X_out.shape[1]:
            col = X_out[:, idx]
            X_out[:, idx] = np.where(col >= 0, np.log1p(col), col)
    return X_out


def normalize_zscore(X: np.ndarray, use_log1p: bool = True) -> np.ndarray:
    Xw = apply_log1p(X) if use_log1p else X
    mu = Xw.mean(axis=0)
    sigma = Xw.std(axis=0)
    sigma[sigma == 0] = 1.0
    return (Xw - mu) / sigma


def normalize_robust(X: np.ndarray, use_log1p: bool = True) -> np.ndarray:
    Xw = apply_log1p(X) if use_log1p else X
    med = np.median(Xw, axis=0)
    q75, q25 = np.percentile(Xw, [75, 25], axis=0)
    iqr = q75 - q25
    zero_iqr = iqr == 0
    if np.any(zero_iqr):
        std = Xw.std(axis=0)
        iqr[zero_iqr] = np.where(std[zero_iqr] > 0, std[zero_iqr], 1.0)
    return (Xw - med) / iqr


def normalize_theoretical(X: np.ndarray, use_log1p: bool = True) -> np.ndarray:
    Xw = apply_log1p(X) if use_log1p else X
    if Xw.shape[1] != THEORETICAL_RANGES.shape[0]:
        raise ValueError(f"Ожидали {THEORETICAL_RANGES.shape[0]} признаков, получили {Xw.shape[1]}")
    ranges = THEORETICAL_RANGES.copy()
    if use_log1p:
        for idx in LOG1P_INDICES:
            if idx < ranges.shape[0]:
                ranges[idx, 0] = np.log1p(max(ranges[idx, 0], 0))
                ranges[idx, 1] = np.log1p(max(ranges[idx, 1], 0))
    lo, hi = ranges[:, 0], ranges[:, 1]
    Xn = (Xw - lo) / (hi - lo)
    return np.clip(Xn, 0.0, 1.0)


def describe_ranges() -> str:
    lines = []
    for i, name in enumerate(FEATURE_NAMES):
        lo, hi = THEORETICAL_RANGES[i]
        log = " [log1p]" if i in LOG1P_INDICES else ""
        lines.append(f"{i:2d}  {name:28s}  [{lo:g}, {hi:g}]{log}")
    return "\n".join(lines)