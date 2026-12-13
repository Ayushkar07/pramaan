"""One command, end to end:  python run.py            (all four subsets)
                            python run.py FD001      (one subset)

ingest -> clean -> features -> onset -> physics + data witnesses -> triage agent -> work orders
-> evaluation on the NASA test set and on held-out run-to-failure engines -> MLflow (tracking + registry)."""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pramaan import config as C, tracking                                     # noqa: E402
from pramaan.agent import RULES, work_order, dumps                            # noqa: E402
from pramaan.evaluate import snapshot_metrics, lifetime_metrics, confusion    # noqa: E402
from pramaan.ingest import load_subset, split_units, data_hash                # noqa: E402
from pramaan.pipeline import Pramaan                                          # noqa: E402

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def jround(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def run_subset(sub, data_dir, out_root, client, units_fit=None, tag="baseline", version_note=""):
    t0 = time.time()
    out = Path(out_root) / sub
    (out / "work_orders").mkdir(parents=True, exist_ok=True)
    train, test, rul = load_subset(sub, data_dir)
    sp = split_units(train.unit.unique())
    fit_units = units_fit if units_fit is not None else sp["fit"]
    dh = data_hash(sub, data_dir)
    model_name = f"pramaan-{sub}"

    with mlflow.start_run(run_name=f"{sub}-{tag}") as run:
        bundle = Pramaan(sub).fit(train, fit_units)
        t_fit = time.time() - t0
        # current fleet state: NASA test engines (full history kept for the dashboard)
        hist, F, rep = bundle.predict(test, rul, rows="all")
        last = hist[(hist.groupby("unit")["cycle"].transform("max") == hist["cycle"])].copy()
        # held-out run-to-failure engines, replayed cycle by cycle
        val_hist, _, _ = bundle.predict(train[train.unit.isin(sp["val"])], rows="all", labelled=True)

        m = snapshot_metrics(last)
        life = lifetime_metrics(val_hist)
        cm = confusion(last)

        # work orders for the current fleet state
        drivers, per_sensor = bundle.ml.drivers(F.loc[last.index])
        try:
            mv = int(tracking.latest_version(client, model_name).version) + 1
        except Exception:
            mv = 1
        versions = {"model": f"{model_name} v{mv}", "rules": C.RULES_VERSION, "data_sha256": dh, "mlflow_run": run.info.run_id[:8]}
        wos = []
        for (i, r), drv in zip(last.iterrows(), drivers):
            if r["route"] == "MONITOR":
                continue
            dec = {k: r[k] for k in ("severity", "route", "rule", "corroborated", "evidence", "reasons")}
            wo = work_order(r, dec, drv, sub, versions)
            wos.append(wo)
            (out / "work_orders" / f"{wo['work_order_id']}.json").write_text(dumps(wo))
        last["drivers"] = [", ".join(f"{C.SENSOR_NAMES[s]} ({v:+.1f})" for s, v in d) for d in drivers]

        # persist
        joblib.dump(bundle, out / "bundle.joblib")
        hist.to_parquet(out / "test_history.parquet")
        val_hist.to_parquet(out / "val_history.parquet")
        last.to_csv(out / "fleet_snapshot.csv", index=False)
        pd.DataFrame([{k: v for k, v in w.items() if not isinstance(v, (dict, list))} for w in wos]).to_csv(out / "work_orders.csv", index=False)
        cm.to_csv(out / "severity_confusion.csv")
        bundle.ml.importance().to_csv(out / "sensor_importance.csv", header=["gain"])
        info = {
            "subset": sub, "tag": tag, "note": version_note, "data_sha256": dh,
            "fit_engines": len(fit_units), "val_engines": len(sp["val"]), "test_engines": int(test.unit.nunique()),
            "regimes": bundle.cleaner.n_regimes, "sensors_kept": bundle.cleaner.sensors, "sensors_dropped": bundle.cleaner.flat,
            "n_features": bundle.n_features, "train_rows": bundle.n_rows,
            "hi_weights": bundle.physics.hi_weights, "phi": bundle.physics.phi, "D_f": bundle.physics.D_f,
            "beta_prior_mean": float(bundle.physics.mu0[1]), "beta_prior_sd": float(np.sqrt(bundle.physics.S0[1, 1])),
            "prior_engines": bundle.physics.n_prior_engines, "onset_k": bundle.onset.k, "onset_h": bundle.onset.h,
            "conformal_q_lo": bundle.ml.q_lo, "conformal_q_hi": bundle.ml.q_hi, "oof_coverage": bundle.oof_coverage,
            "gate": bundle.gate, "clean_report_test": rep, "fit_seconds": round(t_fit, 1),
            "total_seconds": round(time.time() - t0, 1), "work_orders": len(wos),
        }
        (out / "metrics.json").write_text(json.dumps({"snapshot": jround(m), "lifetime": jround(life), "info": info}, indent=2, default=str))

        # MLflow
        mlflow.log_params({"subset": sub, "tag": tag, "data_sha256": dh, "rul_cap": C.RUL_CAP, "windows": str(C.WINDOWS),
                           "ewma_alpha": C.EWMA_ALPHA, "cv_folds": C.CV_FOLDS, "review_budget": C.REVIEW_BUDGET,
                           "phys_forget": C.PHYS_FORGET, "rules_version": C.RULES_VERSION, "fit_engines": len(fit_units),
                           "n_features": bundle.n_features, "regimes": bundle.cleaner.n_regimes,
                           "sev_thresholds": f"{C.SEV_CRITICAL}/{C.SEV_HIGH}/{C.SEV_MEDIUM}"})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in m.items() if isinstance(v, (int, float)) and np.isfinite(v)})
        mlflow.log_metrics({f"val_{k}": float(v) for k, v in life.items() if isinstance(v, (int, float)) and np.isfinite(v)})
        mlflow.log_metric("oof_coverage", bundle.oof_coverage)
        mlflow.log_artifact(str(out / "metrics.json"))
        mlflow.log_artifact(str(out / "severity_confusion.csv"))
        mlflow.log_artifact(str(out / "work_orders.csv"))
        mlflow.set_tags({"subset": sub, "stage": tag})
        tracking.log_bundle(out / "bundle.joblib", model_name, ROOT / "pramaan")
        v = tracking.latest_version(client, model_name)
        if tag == "baseline":
            tracking.set_alias(client, model_name, "champion", v.version)
        info["model_version"] = int(v.version)
        (out / "metrics.json").write_text(json.dumps({"snapshot": jround(m), "lifetime": jround(life), "info": info}, indent=2, default=str))

    print(f"[{sub}] fit {t_fit:.0f}s total {time.time() - t0:.0f}s | RMSE {m['rmse']:.2f} NASA {m['nasa_score']:.0f} "
          f"cov {m['coverage_80']:.2f} | auto {m['route_auto']:.2f} planner {m['route_planner']:.2f} | "
          f"crit caught {m['critical_caught_auto']}/{m['true_critical']} missed {m['missed_urgent']} | "
          f"val: no-alert failures {life['failures_without_critical_alert']} lead {life['critical_lead_median']:.0f} | WOs {len(wos)}")
    return m, life, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="*", default=SUBSETS)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args()
    client = tracking.setup(a.out)
    for sub in a.subsets:
        run_subset(sub, a.data, a.out, client)
    write_summary(a.out)


def write_summary(out_dir):
    """Summary across every subset that has finished (safe to rebuild at any time)."""
    rows = []
    for mf in sorted(Path(out_dir).glob("FD00*/metrics.json")):
        d = json.loads(mf.read_text())
        m, life = d["snapshot"], d["lifetime"]
        rows.append({"subset": mf.parent.name, **{k: m[k] for k in ("engines", "rmse", "rmse_uncapped_truth", "nasa_score", "coverage_80", "below_p10",
                                                                     "band_width_mean", "physics_rmse", "route_auto", "route_planner", "route_monitor",
                                                                     "true_critical", "critical_caught_auto", "missed_urgent",
                                                                     "early_pull_critical_true_gt40", "rmse_corroborated", "rmse_contested",
                                                                     "cost_plan_at_p10", "cost_plan_at_p50", "cost_plan_at_p90")},
                     **{f"val_{k}": life[k] for k in ("failures_without_critical_alert", "critical_lead_min", "critical_lead_median",
                                                      "critical_issued_too_early_gt40", "rows_coverage_80")}})
    summary = pd.DataFrame(rows)
    summary.to_csv(Path(out_dir) / "summary.csv", index=False)
    (Path(out_dir) / "rules.json").write_text(json.dumps({"version": C.RULES_VERSION, "rules": RULES}, indent=2))
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
