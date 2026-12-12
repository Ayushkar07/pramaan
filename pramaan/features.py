"""Stage 2: rolling-window features and self-baseline drift (vectorised, causal)."""
import numpy as np
import pandas as pd

from . import config as C


def _unit_starts(units):
    u = np.asarray(units)
    start = np.zeros(len(u), dtype=int)
    change = np.r_[True, u[1:] != u[:-1]]
    idx = np.where(change)[0]
    start[idx] = idx
    return np.maximum.accumulate(start)


def _rolling_sums(V, starts, w):
    """Window sums over the last w rows of the same engine. V: (n, k) with NaN treated as missing."""
    n = V.shape[0]
    valid = ~np.isnan(V)
    Vz = np.where(valid, V, 0.0)
    cs = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(Vz, 0)])
    cn = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(valid, 0)])
    i = np.arange(n)
    lo = np.maximum(i - w + 1, starts)
    return cs[i + 1] - cs[lo], cn[i + 1] - cn[lo]


def build_features(df, sensors):
    """df must be sorted by unit, cycle and contain z_<sensor> columns."""
    zc = [f"z_{s}" for s in sensors]
    X = df[zc].to_numpy(dtype=float)
    t = df["cycle"].to_numpy(dtype=float)[:, None] * np.ones((1, X.shape[1]))
    t = np.where(np.isnan(X), np.nan, t)
    starts = _unit_starts(df["unit"].to_numpy())
    feats = {}
    for w in C.WINDOWS:
        sx, n = _rolling_sums(X, starts, w)
        sxx, _ = _rolling_sums(X * X, starts, w)
        st, _ = _rolling_sums(t, starts, w)
        stt, _ = _rolling_sums(t * t, starts, w)
        stx, _ = _rolling_sums(t * X, starts, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = sx / n
            var = (sxx - sx * sx / n) / (n - 1)
            den = n * stt - st * st
            slope = (n * stx - st * sx) / den
        mean[n < 1] = np.nan
        std = np.sqrt(np.clip(var, 0, None))
        std[n < 2] = np.nan
        slope[(n < 3) | (np.abs(den) < 1e-9)] = np.nan
        for j, s in enumerate(sensors):
            feats[f"{s}_mean{w}"] = mean[:, j]
            feats[f"{s}_std{w}"] = std[:, j]
            feats[f"{s}_slope{w}"] = slope[:, j]
    # self-baseline drift: current smoothed value minus the engine's own mean over its first cycles
    base = baseline(df, zc)
    for j, s in enumerate(sensors):
        feats[f"{s}_drift"] = X[:, j] - base[:, j]
    F = pd.DataFrame(feats, index=df.index)
    F["age"] = df["cycle"].to_numpy(dtype=float)
    return F


def baseline(df, zc):
    """Causal baseline: expanding mean over cycles <= min(t, BASELINE_CYCLES) of each engine."""
    X = df[zc].to_numpy(dtype=float)
    starts = _unit_starts(df["unit"].to_numpy())
    pos = np.arange(len(df)) - starts           # 0-based position inside the engine
    Xb = np.where((pos < C.BASELINE_CYCLES)[:, None], X, np.nan)
    valid = ~np.isnan(Xb)
    cs = np.cumsum(np.where(valid, Xb, 0.0), 0)
    cn = np.cumsum(valid, 0)
    cs_s = np.vstack([np.zeros((1, X.shape[1])), cs])[starts]
    cn_s = np.vstack([np.zeros((1, X.shape[1])), cn])[starts]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cs - cs_s) / (cn - cn_s)


def sample_weights(rul):
    return np.where(np.asarray(rul) < C.NEAR_FAILURE_RUL, C.NEAR_FAILURE_WEIGHT, 1.0)
