"""Onset detector: Mahalanobis distance from each engine's own healthy baseline + one-sided CUSUM."""
import numpy as np
import pandas as pd

from . import config as C
from .features import baseline, _unit_starts


class OnsetDetector:
    def fit(self, df, sensors):
        self.zc = [f"z_{s}" for s in sensors]
        R = self._residuals(df)
        pos = df.groupby("unit").cumcount().to_numpy()
        healthy = (pos >= C.BASELINE_CYCLES) & (pos < C.BASELINE_CYCLES + C.HEALTHY_CYCLES)
        H = R[healthy]
        H = H[~np.isnan(H).any(1)]
        cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
        self.icov = np.linalg.inv(cov)
        d = self._dist(H)
        self.k = float(np.quantile(d, C.CUSUM_K_Q))
        self.h = C.CUSUM_H
        return self

    def _residuals(self, df):
        X = df[self.zc].to_numpy(dtype=float) if hasattr(self, "zc") else None
        return X - baseline(df, self.zc)

    def _dist(self, R):
        R = np.nan_to_num(R)
        return np.sqrt(np.einsum("ij,jk,ik->i", R, self.icov, R) / R.shape[1])

    def transform(self, df):
        """Adds: md (normalised Mahalanobis distance), cusum, onset_flag, onset_cycle (change-point estimate, causal)."""
        d = self._dist(self._residuals(df))
        units = df["unit"].to_numpy()
        cyc = df["cycle"].to_numpy()
        pos = df.groupby("unit").cumcount().to_numpy()
        S = np.zeros(len(df))
        flag = np.zeros(len(df), bool)
        onset = np.full(len(df), np.nan)
        prev_u, s, last_zero, alarm_at = None, 0.0, None, None
        for i in range(len(df)):
            if units[i] != prev_u:
                prev_u, s, last_zero, alarm_at = units[i], 0.0, cyc[i], None
            if pos[i] >= C.BASELINE_CYCLES:
                s = max(0.0, s + d[i] - self.k)
            if s == 0.0:
                last_zero = cyc[i]
            if alarm_at is None and s > self.h:
                alarm_at = last_zero
            S[i] = s
            if alarm_at is not None:
                flag[i] = True
                onset[i] = alarm_at
        out = pd.DataFrame({"md": d, "cusum": S, "onset_flag": flag, "onset_cycle": onset}, index=df.index)
        return out
