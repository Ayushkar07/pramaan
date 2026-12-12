"""Stage 1: ingest, validate and clean."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config as C


def read_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(C.COLS):
        raise ValueError(f"{path}: expected {len(C.COLS)} columns, found {df.shape[1]}")
    df.columns = C.COLS
    return df


def load_subset(subset, data_dir="data"):
    d = Path(data_dir)
    train = read_raw(d / f"train_{subset}.txt")
    test = read_raw(d / f"test_{subset}.txt")
    rul = pd.read_csv(d / f"RUL_{subset}.txt", sep=r"\s+", header=None).iloc[:, 0]
    rul.index = np.arange(1, len(rul) + 1)
    rul.name = "true_rul"
    return train, test, rul


def data_hash(subset, data_dir="data"):
    h = hashlib.sha256()
    for kind in ("train", "test", "RUL"):
        h.update(Path(data_dir, f"{kind}_{subset}.txt").read_bytes())
    return h.hexdigest()[:12]


def validate_schema(df):
    """Hard checks that would stop the pipeline. Returns a small report."""
    report = {}
    num = df[C.COLS].apply(pd.to_numeric, errors="coerce")
    bad = int(num[["unit", "cycle"]].isna().sum().sum())
    if bad:
        raise ValueError(f"{bad} non-numeric unit/cycle values")
    df = df.copy()
    df[C.COLS] = num
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    dup = int(df.duplicated(["unit", "cycle"]).sum())
    df = df.drop_duplicates(["unit", "cycle"], keep="last")
    report["rows"] = int(len(df))
    report["engines"] = int(df.unit.nunique())
    report["duplicates_dropped"] = dup
    report["missing_values_in"] = int(df[C.SENSORS].isna().sum().sum())
    return df.reset_index(drop=True), report


def _fill_short_gaps(df, cols, limit):
    """Forward-fill NaN runs of length <= limit inside each engine. Longer runs are left as NaN."""
    out = df[cols].copy()
    filled = 0
    for c in cols:
        s = df[c]
        isna = s.isna()
        if not isna.any():
            continue
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby([df["unit"], run_id]).transform("sum")
        short = isna & (run_len <= limit)
        ff = s.groupby(df["unit"]).ffill()
        out.loc[short, c] = ff[short]
        filled += int(short.sum() - out.loc[short, c].isna().sum())
    return out, filled


class Cleaner:
    """Learns regimes, flat sensors, per-regime scaling and plausible ranges on training engines only."""

    def fit(self, train):
        os_ = train[C.SETTINGS].to_numpy()
        self.os_mean, self.os_std = os_.mean(0), os_.std(0) + 1e-9
        k = len(np.unique(np.c_[train.os1.round(0), train.os3.round(0)], axis=0))
        self.n_regimes = int(k)
        Z = (os_ - self.os_mean) / self.os_std
        self.km = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit(Z)
        reg = self.km.labels_
        d = np.linalg.norm(Z - self.km.cluster_centers_[reg], axis=1)
        self.regime_dist_max = float(np.quantile(d, 0.999) * 3 + 1e-3)

        tr = train.assign(regime=reg)
        # flat sensors: (near-)constant inside every regime
        flat = []
        for s in C.SENSORS:
            g = tr.groupby("regime")[s]
            if (g.nunique() <= 3).all() or (g.std() < 1e-6).all():
                flat.append(s)
        self.flat = flat
        self.sensors = [s for s in C.SENSORS if s not in flat]
        self.mu = tr.groupby("regime")[self.sensors].mean()
        self.sd = tr.groupby("regime")[self.sensors].std().replace(0, 1.0).fillna(1.0)
        return self

    def regime(self, df):
        Z = (df[C.SETTINGS].to_numpy() - self.os_mean) / self.os_std
        reg = self.km.predict(np.nan_to_num(Z))
        d = np.linalg.norm(Z - self.km.cluster_centers_[reg], axis=1)
        return reg, d <= self.regime_dist_max

    def transform(self, df):
        """Returns a frame with regime, regime-normalised + smoothed sensors (z_*), and data-quality fields."""
        df, report = validate_schema(df)
        reg, reg_ok = self.regime(df)
        df["regime"] = reg
        df["regime_ok"] = reg_ok
        mu = self.mu.loc[reg].to_numpy()
        sd = self.sd.loc[reg].to_numpy()
        Z = (df[self.sensors].to_numpy() - mu) / sd
        spikes = np.abs(Z) > C.RANGE_SIGMA
        report["range_violations"] = int(spikes.sum())
        Z[spikes] = np.nan
        zc = [f"z_{s}" for s in self.sensors]
        zdf = pd.DataFrame(Z, columns=zc, index=df.index)
        zdf["unit"] = df["unit"]
        filled_df, n_filled = _fill_short_gaps(zdf, zc, C.FFILL_LIMIT)
        report["values_filled"] = n_filled
        still = filled_df.isna()
        report["values_left_missing"] = int(still.sum().sum())
        df["dq"] = 1.0 - still.mean(axis=1).to_numpy()
        df["gap_flag"] = still.any(axis=1).to_numpy()
        # EWMA smoothing inside each engine (causal; ignores missing values)
        sm = filled_df.groupby(df["unit"]).transform(
            lambda x: x.ewm(alpha=C.EWMA_ALPHA, ignore_na=True).mean())
        sm = sm.mask(still)          # long gaps stay missing: never invented
        for c in zc:
            df[c] = sm[c].to_numpy()
        # rolling data-quality over the last 5 cycles drives the "bad data" flag
        df["dq_recent"] = df.groupby("unit")["dq"].transform(lambda x: x.rolling(5, min_periods=1).mean())
        df["bad_data"] = (df["dq_recent"] < C.DQ_MIN) | (~df["regime_ok"])
        return df, report


def add_rul(df, test_rul=None):
    """True RUL for every row. Training engines run to failure; test engines are offset by the NASA RUL file."""
    last = df.groupby("unit")["cycle"].transform("max")
    rul = last - df["cycle"]
    if test_rul is not None:
        rul = rul + df["unit"].map(test_rul)
    df["rul"] = rul.astype(float)
    df["rul_cap"] = np.minimum(df["rul"], C.RUL_CAP)
    return df


def split_units(units, seed=C.SEED):
    rng = np.random.default_rng(seed)
    u = np.array(sorted(units))
    rng.shuffle(u)
    n = len(u)
    a = int(round(n * C.SPLIT["fit"]))
    return {"fit": sorted(u[:a].tolist()), "val": sorted(u[a:].tolist())}


def corrupt(df, seed=0, missing=0.05, gap_frac=0.05, spike=0.01, noise_mult=1.5):
    """Stress test: random dropouts, long gaps, spikes and extra noise on informative sensors."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    sens = [s for s in C.SENSORS if df[s].std() > 1e-6]
    X = df[sens].to_numpy(dtype=float)
    sd = df[sens].std().to_numpy()
    X = X + rng.normal(0, 1, X.shape) * sd * np.sqrt(max(noise_mult ** 2 - 1, 0)) * 0.5
    X[rng.random(X.shape) < missing] = np.nan
    n_sp = int(spike * X.size)
    idx = rng.integers(0, X.shape[0], n_sp), rng.integers(0, X.shape[1], n_sp)
    X[idx] = X[idx] + rng.choice([-1, 1], n_sp) * 20 * sd[idx[1]]
    # long gaps: 5-8 consecutive cycles of a whole engine's sensors
    units = df["unit"].unique()
    for u in rng.choice(units, size=max(1, int(gap_frac * len(units) * 4)), replace=True):
        rows = np.where(df["unit"].to_numpy() == u)[0]
        if len(rows) < 20:
            continue
        L = int(rng.integers(5, 9))
        st = int(rng.integers(0, len(rows) - L - 1))
        X[rows[st:st + L], :] = np.nan
    df[sens] = X
    return df
