"""Data witness: quantile gradient boosting (LightGBM) + conformalized quantile regression calibrated on out-of-fold
predictions (Mondrian, per risk zone; corrections applied to the final model, not fold-specific CV+) + TreeSHAP drivers."""
import numpy as np
import pandas as pd
import lightgbm as lgb

from . import config as C


class DataWitness:
    def fit(self, X, y, w=None):
        self.features = list(X.columns)
        self.models = {}
        for q in C.QUANTILES:
            # boost_from_average=False: with >10 % of targets tied at RUL_CAP the default start (the global quantile)
            # gives every row the same gradient and the upper quantile never splits
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=C.SEED, boost_from_average=False,
                                  **C.LGB_PARAMS)
            m.fit(X, y, sample_weight=w)
            self.models[q] = m
        return self

    def raw(self, X):
        P = np.column_stack([self.models[q].predict(X[self.features]) for q in C.QUANTILES])
        P.sort(axis=1)                        # no quantile crossing
        return P

    ZONES = (0, 40, 80, float("inf"))        # Mondrian groups on the predicted median RUL

    def _zone(self, p50):
        return np.digitize(p50, self.ZONES[1:-1], right=True)

    def oof(self, X, y, w, groups, folds=C.CV_FOLDS):
        """Out-of-fold raw quantile predictions with engine-grouped folds (no engine in its own fold's model)."""
        u = np.unique(groups)
        rng = np.random.default_rng(C.SEED)
        rng.shuffle(u)
        fold_of = {g: i % folds for i, g in enumerate(u)}
        f = np.array([fold_of[g] for g in groups])
        P = np.zeros((len(y), len(C.QUANTILES)))
        for k in range(folds):
            tr, te = f != k, f == k
            sub = DataWitness().fit(X[tr], y[tr], None if w is None else w[tr])
            P[te] = sub.raw(X[te])
        return P

    def calibrate(self, P, y):
        """Mondrian conformalised quantile regression on out-of-fold predictions P: each tail calibrated
        separately inside each predicted-RUL zone (<=40, 40-80, >80), so coverage holds near failure too."""
        y = np.asarray(y, float)
        z = self._zone(P[:, 1])
        self.q_lo, self.q_hi, self.n_calib = {}, {}, {}
        for g in range(len(self.ZONES) - 1):
            m = z == g
            n = int(m.sum())
            self.n_calib[g] = n
            if n < 30:                        # too few points: fall back to the pooled correction
                m = np.ones(len(y), bool); n = len(y)
            lvl_lo = min(1.0, np.ceil((n + 1) * (1 - C.ALPHA_LO)) / n)
            lvl_hi = min(1.0, np.ceil((n + 1) * (1 - C.ALPHA_HI)) / n)
            self.q_lo[g] = float(np.quantile(P[m, 0] - y[m], lvl_lo))
            self.q_hi[g] = float(np.quantile(y[m] - P[m, 2], lvl_hi))
        return self

    def predict(self, X):
        P = self.raw(X)
        z = self._zone(P[:, 1])
        qlo = np.array([self.q_lo[g] for g in z]); qhi = np.array([self.q_hi[g] for g in z])
        mid = np.clip(P[:, 1], 0, None)
        lo = np.clip(P[:, 0] - qlo, 0, None)
        hi = P[:, 2] + qhi
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)       # always 0 <= P10 <= P50 <= P90
        return pd.DataFrame({"ml_p10": lo, "ml_p50": mid, "ml_p90": hi}, index=X.index)

    def drivers(self, X, top=3):
        """TreeSHAP contributions of the median model, summed per physical sensor."""
        contrib = self.models[0.5].booster_.predict(X[self.features], pred_contrib=True)[:, :-1]
        sensor = [f.split("_")[0] if f.startswith("s") else f for f in self.features]
        cdf = pd.DataFrame(contrib, columns=sensor, index=X.index)
        per = cdf.T.groupby(level=0).sum().T
        out = []
        for _, row in per.iterrows():
            r = row.drop(labels=["age"], errors="ignore")
            idx = r.abs().sort_values(ascending=False).index[:top]
            out.append([(s, float(r[s])) for s in idx])
        return out, per

    def importance(self):
        imp = pd.Series(self.models[0.5].booster_.feature_importance("gain"), index=self.features)
        sensor = [f.split("_")[0] if f.startswith("s") else f for f in self.features]
        return imp.groupby(sensor).sum().sort_values(ascending=False)
