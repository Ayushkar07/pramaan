"""Extra analyses for the dashboard (run after run.py and retrain_demo.py):

* baselines + ablation: simple models on the same features, and the same model without our cleaning
* drift heatmap: PSI of the monitored features for every retraining batch
* data quality: operating regimes, dropped sensors, how much each sensor is driven by flight condition
* registry export: MLflow model versions and aliases as JSON (so the dashboard also works without MLflow)

    python extras.py
"""
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")

import lightgbm as lgb  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pramaan import config as C  # noqa: E402
from pramaan.evaluate import nasa_score, psi, rmse  # noqa: E402
from pramaan.features import build_features, sample_weights  # noqa: E402
from pramaan.ingest import add_rul, load_subset, split_units  # noqa: E402

OUT = ROOT / "outputs"
EXT = OUT / "extras"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def _last(df):
    return (df.groupby("unit")["cycle"].transform("max") == df["cycle"]).to_numpy()


def _score(p, y):
    p = np.clip(np.asarray(p, float), 0, None)
    yc = np.minimum(y, C.RUL_CAP)
    return {"rmse": rmse(p, yc), "rmse_raw_truth": rmse(p, y), "nasa_score": nasa_score(p, yc)}


def _raw_features(df, sensors, mu, sd):
    """Ablation input: sensors only z-scored globally (no regime normalisation, no spike removal, no smoothing)."""
    d = df[["unit", "cycle"]].copy()
    for s in sensors:
        d[f"z_{s}"] = (df[s].to_numpy(float) - mu[s]) / sd[s]
    return build_features(d, sensors)


def baselines(sub):
    b = joblib.load(OUT / sub / "bundle.joblib")
    met = json.loads((OUT / sub / "metrics.json").read_text())["snapshot"]
    train, test, rul = load_subset(sub, ROOT / "data")
    fit = train[train.unit.isin(b.units_fit)].sort_values(["unit", "cycle"]).reset_index(drop=True)
    tst = test.sort_values(["unit", "cycle"]).reset_index(drop=True)
    df, _ = b.cleaner.transform(fit)
    df = add_rul(df)
    F, y, w = build_features(df, b.cleaner.sensors), df["rul_cap"].to_numpy(), sample_weights(df["rul"])
    dt, _ = b.cleaner.transform(tst)
    dt = add_rul(dt, rul)
    Ft, m = build_features(dt, b.cleaner.sensors), _last(dt)
    yt = dt["rul"].to_numpy()[m]
    res = []

    def add(name, kind, p, note, sec):
        res.append({"model": name, "kind": kind, **_score(p, yt), "note": note, "fit_seconds": round(sec, 1)})

    t0 = time.time()
    add("Fleet average (no model)", "baseline", np.full(m.sum(), y.mean()), "always predicts the average remaining life", time.time() - t0)
    t0 = time.time()
    lr = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0)).fit(F, y, ridge__sample_weight=w)
    add("Linear regression", "baseline", lr.predict(Ft[m]), "same cleaned features, straight-line model", time.time() - t0)
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=150, max_features=0.3, min_samples_leaf=10, n_jobs=-1, random_state=C.SEED)
    rf.fit(F, y, sample_weight=w)
    add("Random forest", "baseline", rf.predict(Ft[m]), "same cleaned features, 150 trees", time.time() - t0)
    # ablation: our data-witness model, but on raw sensors (no regime normalisation / cleaning)
    t0 = time.time()
    mu, sd = fit[b.cleaner.sensors].mean(), fit[b.cleaner.sensors].std().replace(0, 1)
    Fr, Frt = _raw_features(fit, b.cleaner.sensors, mu, sd), _raw_features(tst, b.cleaner.sensors, mu, sd)
    q = lgb.LGBMRegressor(objective="quantile", alpha=0.5, random_state=C.SEED, boost_from_average=False, **C.LGB_PARAMS)
    q.fit(Fr, y, sample_weight=w)
    add("Our model WITHOUT our data cleaning", "ablation", q.predict(Frt[m]), "same LightGBM, raw sensors (no regime normalisation)", time.time() - t0)
    res.append({"model": "PRAMAAN physics witness", "kind": "ours", "rmse": met["physics_rmse"], "rmse_raw_truth": float("nan"),
                "nasa_score": float("nan"), "note": "damage law + Bayesian fleet prior, no ML", "fit_seconds": float("nan")})
    res.append({"model": "PRAMAAN data witness (P50)", "kind": "ours", "rmse": met["rmse"], "rmse_raw_truth": met["rmse_uncapped_truth"],
                "nasa_score": met["nasa_score"], "note": "quantile LightGBM on cleaned features", "fit_seconds": float("nan")})
    print(sub, [(r["model"], round(r["rmse"], 2)) for r in res], flush=True)
    return res


def drift():
    """PSI of the monitored features (top-20 by gain of each live model) for every batch of the retraining run."""
    tr1, _, _ = load_subset("FD001", ROOT / "data")
    tr3, _, _ = load_subset("FD003", ROOT / "data")
    sp1 = split_units(tr1.unit.unique())
    rng = np.random.default_rng(C.SEED)
    u3 = rng.permutation(sorted(tr3.unit.unique()))
    b3u = sorted(u3[:50].tolist())
    v1 = joblib.load(OUT / "mlops" / "fleet_v1.joblib")
    v2 = joblib.load(OUT / "mlops" / "fleet_v2.joblib")
    batches = [("batch 1 · FD001", v1, tr1[tr1.unit.isin(sp1["val"])]),
               ("batch 2 · FD003", v1, tr3[tr3.unit.isin(b3u)]),
               ("batch 3 · FD003 (after retrain)", v2, tr3[~tr3.unit.isin(b3u)])]

    def top20(bnd):
        imp = bnd.ml.models[0.5].booster_.feature_importance("gain")
        return [bnd.ml.features[i] for i in np.argsort(imp)[::-1][:20]]

    feats = list(dict.fromkeys(top20(v1) + top20(v2)))
    rows = {}
    for name, bnd, raw in batches:
        df, _ = bnd.cleaner.transform(raw.sort_values(["unit", "cycle"]).reset_index(drop=True))
        F = build_features(df, bnd.cleaner.sensors)
        mon = set(top20(bnd))
        rows[name] = {f: (psi(bnd.feature_ref[f], F[f]) if f in F and f in bnd.feature_ref else None) for f in feats}
        rows[name]["_monitored"] = sorted(mon)
    return {"features": feats, "batches": rows, "psi_alert": C.PSI_ALERT}


def data_quality(sub):
    b = joblib.load(OUT / sub / "bundle.joblib")
    info = json.loads((OUT / sub / "metrics.json").read_text())["info"]
    train, test, _ = load_subset(sub, ROOT / "data")
    fit = train[train.unit.isin(b.units_fit)].reset_index(drop=True)
    reg, _ = b.cleaner.regime(fit)
    centers = b.cleaner.km.cluster_centers_ * b.cleaner.os_std + b.cleaner.os_mean
    counts = np.bincount(reg, minlength=b.cleaner.n_regimes)
    explained = {}
    for s in b.cleaner.sensors:
        x = fit[s].to_numpy(float)
        tot = x.var()
        within = sum(x[reg == k].var() * (reg == k).sum() for k in range(b.cleaner.n_regimes)) / len(x)
        explained[s] = float(1 - within / tot) if tot > 0 else 0.0
    lifetimes = train.groupby("unit")["cycle"].max()
    return {
        "regimes": [{"regime": int(k), "altitude_kft": float(c[0]), "mach": float(c[1]), "tra": float(c[2]), "rows": int(n)}
                    for k, (c, n) in enumerate(zip(centers, counts))],
        "sensors_kept": info["sensors_kept"], "sensors_dropped": info["sensors_dropped"],
        "share_of_variation_from_flight_condition": explained,
        "clean_report_train": b.clean_report, "clean_report_test": info["clean_report_test"],
        "train_engines": int(train.unit.nunique()), "test_engines": int(test.unit.nunique()),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "lifetime_cycles": {"min": int(lifetimes.min()), "median": float(lifetimes.median()), "max": int(lifetimes.max()),
                            "p05": float(lifetimes.quantile(0.05)), "p10": float(lifetimes.quantile(0.10))},
        "lifetimes": lifetimes.astype(int).tolist(),
    }


def registry():
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
    cl = MlflowClient()
    rows = []
    for rm in cl.search_registered_models():
        aliases = {}
        try:
            aliases = dict(cl.get_registered_model(rm.name).aliases)
        except Exception:
            pass
        for v in cl.search_model_versions(f"name='{rm.name}'"):
            run = cl.get_run(v.run_id)
            rows.append({"model": rm.name, "version": int(v.version),
                         "aliases": [a for a, ver in aliases.items() if str(ver) == str(v.version)],
                         "run_id": v.run_id, "run_name": run.info.run_name, "created": int(v.creation_timestamp),
                         "params": dict(run.data.params), "metrics": dict(run.data.metrics), "tags": {k: t for k, t in run.data.tags.items() if not k.startswith("mlflow.")}})
    return sorted(rows, key=lambda r: (r["model"], r["version"]))


def main():
    EXT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (EXT / "registry.json").write_text(json.dumps(registry(), indent=2, default=str))
    dq = {s: data_quality(s) for s in SUBSETS}
    (EXT / "data_quality.json").write_text(json.dumps(dq, indent=2, default=str))
    (EXT / "drift.json").write_text(json.dumps(drift(), indent=2, default=str))
    print("drift done", round(time.time() - t0), "s", flush=True)
    base = {s: baselines(s) for s in SUBSETS}
    (EXT / "baselines.json").write_text(json.dumps(base, indent=2, default=str))
    print("extras done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
