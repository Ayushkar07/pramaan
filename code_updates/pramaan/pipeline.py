"""End-to-end PRAMAAN bundle: clean -> features -> onset -> physics witness + data witness -> triage agent."""
import numpy as np
import pandas as pd

from . import config as C
from .ingest import Cleaner, add_rul
from .features import build_features, sample_weights
from .onset import OnsetDetector
from .physics import PhysicsWitness
from .ml import DataWitness
from .agent import triage

KEEP = ["unit", "cycle", "regime", "regime_ok", "dq", "dq_recent", "bad_data", "gap_flag"]


class Pramaan:
    def __init__(self, subset, version=None):
        self.subset = subset
        self.version = version

    def fit(self, train_raw, units_fit):
        self.units_fit = list(units_fit)
        raw = train_raw[train_raw.unit.isin(units_fit)]
        self.cleaner = Cleaner().fit(raw)
        df, self.clean_report = self.cleaner.transform(raw)
        df = add_rul(df)
        F = build_features(df, self.cleaner.sensors)
        y = df["rul_cap"].to_numpy()
        w = sample_weights(df["rul"])
        self.onset = OnsetDetector().fit(df, self.cleaner.sensors)
        on = self.onset.transform(df)
        self.physics = PhysicsWitness().fit(df, on)
        # data witness: out-of-fold predictions -> cross-conformal calibration; final model on all fit engines
        P_oof = DataWitness().oof(F, y, w, df["unit"].to_numpy())
        self.ml = DataWitness().fit(F, y, w)
        self.ml.calibrate(P_oof, y)
        # evidence-gate normalisers and threshold, from out-of-fold predictions (every 2nd cycle)
        sel = (df.groupby("unit").cumcount() % 2 == 0).to_numpy()
        ph = self.physics.transform(df, on, rows=sel, seed=1)
        z = self.ml._zone(P_oof[:, 1])
        lo = np.clip(P_oof[:, 0] - np.array([self.ml.q_lo[g] for g in z]), 0, None)
        hi = P_oof[:, 2] + np.array([self.ml.q_hi[g] for g in z])
        phys = np.minimum(ph["phys_p50"].to_numpy(), C.RUL_CAP)[sel]
        width = (hi - lo)[sel]
        gap = np.abs(phys - np.clip(P_oof[:, 1], 0, None)[sel])
        s_w, s_g = float(np.std(width)), float(np.std(gap))
        E = width / s_w + gap / s_g
        act = np.minimum(phys, lo[sel]) <= C.SEV_MEDIUM
        self.gate = {"s_w": s_w, "s_g": s_g, "e_max": float(np.quantile(E[act], 1 - C.REVIEW_BUDGET))}
        self.oof_coverage = float(np.mean((y >= lo) & (y <= hi)))
        self.feature_ref = F.sample(min(20000, len(F)), random_state=C.SEED)   # reference for drift monitoring
        self.n_features = F.shape[1]
        self.n_rows = len(F)
        return self

    def predict(self, raw, true_rul=None, rows="last", labelled=False):
        """rows: 'last' (current fleet state), 'all' (full history) or a boolean mask over cleaned rows."""
        df, report = self.cleaner.transform(raw)
        if true_rul is not None or labelled:
            df = add_rul(df, true_rul)
        F = build_features(df, self.cleaner.sensors)
        on = self.onset.transform(df)
        if isinstance(rows, str):
            last = (df.groupby("unit")["cycle"].transform("max") == df["cycle"]).to_numpy()
            need = last if rows == "last" else np.ones(len(df), bool)
        else:
            need = np.asarray(rows)
        ph = self.physics.transform(df, on, rows=need)
        ml = self.ml.predict(F)
        cols = KEEP + [c for c in ("rul", "rul_cap") if c in df]
        out = pd.concat([df[cols], on, ph, ml], axis=1)
        out["need"] = need
        dec = [triage(r, self.gate) if n else None for r, n in zip(out.to_dict("records"), need)]
        for k in ("severity", "route", "rule", "corroborated", "evidence", "reasons"):
            out[k] = [d[k] if d else None for d in dec]
        out["width"] = out["ml_p90"] - out["ml_p10"]
        return out, F, report
