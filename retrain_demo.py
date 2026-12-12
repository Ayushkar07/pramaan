"""MLOps in action: monitor -> trigger -> retrain challenger -> champion/challenger gate -> promote (MLflow aliases).

Story: the fleet model (champion v1) is trained on FD001 engines (HPC fault only).
  Batch 1: 20 more FD001 engines run to failure          -> monitor should stay quiet
  Batch 2: 50 FD003 engines arrive (HPC + unseen FAN fault) -> monitor should fire, retrain, promote only if better
Evaluation for the promotion gate uses the official NASA test engines of FD001 and FD003 (never trained on).
"""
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
from pramaan import config as C, tracking                       # noqa: E402
from pramaan.evaluate import snapshot_metrics                   # noqa: E402
from pramaan.ingest import load_subset, split_units             # noqa: E402
from pramaan.monitor import monitor_batch                       # noqa: E402
from pramaan.pipeline import Pramaan                            # noqa: E402

MODEL = "pramaan-fleet"


def combine(*frames):
    """Stack subsets with non-overlapping engine ids."""
    out, off = [], 0
    for f in frames:
        g = f.copy()
        g["unit"] = g["unit"] + off
        off = int(g["unit"].max()) + 1000
        out.append(g)
    return pd.concat(out, ignore_index=True), off


def evaluate_on_tests(bundle, tests):
    res = {}
    for name, (raw, rul) in tests.items():
        h, _, _ = bundle.predict(raw, rul, rows="last")
        res[name] = snapshot_metrics(h[h["need"]])
    agg = {
        "nasa_score_per_engine": float(np.mean([r["nasa_score_per_engine"] for r in res.values()])),
        "rmse": float(np.sqrt(np.mean([r["rmse"] ** 2 for r in res.values()]))),
        "coverage_80": float(np.mean([r["coverage_80"] for r in res.values()])),
        "planner_rate": float(np.mean([r["route_planner"] for r in res.values()])),
        "missed_urgent": int(sum(r["missed_urgent"] for r in res.values())),
    }
    return res, agg


def main(out_root=ROOT / "outputs"):
    out = Path(out_root) / "mlops"
    out.mkdir(parents=True, exist_ok=True)
    client = tracking.setup(out_root)
    tr1, te1, rul1 = load_subset("FD001", ROOT / "data")
    tr3, te3, rul3 = load_subset("FD003", ROOT / "data")
    sp1 = split_units(tr1.unit.unique())
    rng = np.random.default_rng(C.SEED)
    u3 = rng.permutation(sorted(tr3.unit.unique()))
    batch3_units = sorted(u3[:50].tolist())
    tests = {"FD001_test": (te1, rul1), "FD003_test": (te3, rul3)}
    log = {"story": __doc__.strip(), "steps": []}

    # --- v1 champion: FD001 only
    t0 = time.time()
    with mlflow.start_run(run_name="fleet-v1-champion"):
        v1 = Pramaan("FLEET").fit(tr1, sp1["fit"])
        r1, a1 = evaluate_on_tests(v1, tests)
        joblib.dump(v1, out / "fleet_v1.joblib")
        mlflow.log_params({"training_data": "FD001 fit engines", "engines": len(sp1["fit"]), "rules_version": C.RULES_VERSION})
        mlflow.log_metrics({f"heldout_{k}": v for k, v in a1.items()})
        mlflow.set_tags({"stage": "champion", "scenario": "fleet"})
        tracking.log_bundle(out / "fleet_v1.joblib", MODEL, ROOT / "pramaan")
    v = tracking.latest_version(client, MODEL)
    tracking.set_alias(client, MODEL, "champion", v.version)
    log["steps"].append({"step": "train v1 (FD001)", "version": int(v.version), "heldout": a1, "per_test": r1, "seconds": round(time.time() - t0)})
    print("v1", json.dumps(a1))

    # --- batch 1: in-distribution FD001 engines
    b1 = tr1[tr1.unit.isin(sp1["val"])]
    with mlflow.start_run(run_name="monitor-batch1-FD001"):
        m1, _ = monitor_batch(v1, b1, name="batch 1: 20 FD001 engines")
        mlflow.log_metrics({k: float(v) for k, v in m1.items() if isinstance(v, (int, float, bool))})
        mlflow.set_tags({"stage": "monitor", "scenario": "fleet"})
    log["steps"].append({"step": "monitor batch 1", **m1})
    print("batch1", json.dumps(m1, default=str))

    # --- batch 2: FD003 engines (unseen fan fault)
    b2 = tr3[tr3.unit.isin(batch3_units)]
    with mlflow.start_run(run_name="monitor-batch2-FD003"):
        m2, _ = monitor_batch(v1, b2, name="batch 2: 50 FD003 engines")
        mlflow.log_metrics({k: float(v) for k, v in m2.items() if isinstance(v, (int, float, bool))})
        mlflow.set_tags({"stage": "monitor", "scenario": "fleet"})
    log["steps"].append({"step": "monitor batch 2", **m2})
    print("batch2", json.dumps(m2, default=str))

    if m2["retrain"]:
        t0 = time.time()
        comb, off = combine(tr1[tr1.unit.isin(sp1["fit"])], b2)
        with mlflow.start_run(run_name="fleet-v2-challenger"):
            v2 = Pramaan("FLEET").fit(comb, comb.unit.unique())
            r2, a2 = evaluate_on_tests(v2, tests)
            joblib.dump(v2, out / "fleet_v2.joblib")
            mlflow.log_params({"training_data": "FD001 fit engines + FD003 batch 2", "engines": int(comb.unit.nunique()),
                               "trigger": " | ".join(m2["triggers"]), "rules_version": C.RULES_VERSION})
            mlflow.log_metrics({f"heldout_{k}": v for k, v in a2.items()})
            mlflow.set_tags({"stage": "challenger", "scenario": "fleet"})
            tracking.log_bundle(out / "fleet_v2.joblib", MODEL, ROOT / "pramaan")
        v2v = tracking.latest_version(client, MODEL)
        tracking.set_alias(client, MODEL, "challenger", v2v.version)
        better_score = a2["nasa_score_per_engine"] < a1["nasa_score_per_engine"]
        better_cov = abs(a2["coverage_80"] - 0.8) <= abs(a1["coverage_80"] - 0.8) + 0.02
        safe = a2["missed_urgent"] <= a1["missed_urgent"]
        promote = better_score and better_cov and safe
        if promote:
            tracking.set_alias(client, MODEL, "previous", v.version)
            tracking.set_alias(client, MODEL, "champion", v2v.version)
        log["steps"].append({"step": "retrain v2 (FD001 + FD003 batch)", "version": int(v2v.version), "heldout": a2, "per_test": r2,
                             "gate": {"nasa_score_better": better_score, "coverage_ok": better_cov, "no_new_misses": safe},
                             "promoted": promote, "seconds": round(time.time() - t0)})
        print("v2", json.dumps(a2), "promote", promote)
        # after promotion: the same FD003 batch no longer looks unusual to the new champion
        m3, _ = monitor_batch(v2 if promote else v1, tr3[~tr3.unit.isin(batch3_units)], name="batch 3: 50 new FD003 engines (after retrain)")
        log["steps"].append({"step": "monitor batch 3 with new champion", **m3})
        print("batch3", json.dumps(m3, default=str))
    (out / "retrain_log.json").write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
