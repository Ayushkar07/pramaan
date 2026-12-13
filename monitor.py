"""Monitoring: drift (PSI), witness disagreement (label-free), band coverage (when labels arrive) -> retrain triggers."""
import numpy as np

from . import config as C
from .evaluate import psi, rmse


def monitor_batch(bundle, raw_batch, labelled=True, name="batch"):
    hist, F, rep = bundle.predict(raw_batch, rows="all", labelled=labelled)
    h = hist[hist["need"]]
    # 1) feature drift against the training reference (top features by importance)
    imp = bundle.ml.models[0.5].booster_.feature_importance("gain")
    top = [bundle.ml.features[i] for i in np.argsort(imp)[::-1][:20]]
    psis = {f: psi(bundle.feature_ref[f], F[f]) for f in top}
    drifted = [f for f, v in psis.items() if v > C.PSI_ALERT]
    # 2) witness disagreement in the actionable zone (label-free)
    act = np.minimum(np.minimum(h["phys_p50"], C.RUL_CAP), h["ml_p10"]) <= C.SEV_MEDIUM
    disagree = float((~h.loc[act, "corroborated"].astype(bool)).mean()) if act.any() else 0.0
    ref = C.REVIEW_BUDGET
    planner = float((h["route"] == "PLANNER").mean())
    rep_out = {
        "batch": name, "engines": int(h["unit"].nunique()), "rows": int(len(h)),
        "psi_top20_mean": float(np.mean(list(psis.values()))), "psi_drifted_share": len(drifted) / len(top),
        "psi_drifted_features": drifted[:8],
        "disagreement_rate": disagree, "disagreement_reference": ref, "planner_rate": planner,
        "bad_data_rate": float(h["bad_data"].mean()),
    }
    if labelled:
        y = h["rul_cap"].to_numpy()
        rep_out["coverage_80"] = float(np.mean((y >= h["ml_p10"]) & (y <= h["ml_p90"])))
        rep_out["rmse"] = rmse(h["ml_p50"], y)
    trig = []
    if rep_out["psi_drifted_share"] > C.PSI_FEATURE_SHARE:
        trig.append(f"feature drift: {len(drifted)}/{len(top)} top features PSI > {C.PSI_ALERT}")
    if disagree > ref + C.DISAGREE_DELTA:
        trig.append(f"witness disagreement {disagree:.0%} vs reference {ref:.0%} (label-free)")
    if labelled and rep_out["coverage_80"] < C.COVERAGE_MIN:
        trig.append(f"band coverage {rep_out['coverage_80']:.0%} < {C.COVERAGE_MIN:.0%}")
    if labelled and rep_out["engines"] >= C.NEW_ENGINES_MIN:
        rep_out["new_run_to_failure_engines"] = rep_out["engines"]
    rep_out["triggers"] = trig
    # new labelled engines alone justify a retrain only together with a signal that the model is off
    rep_out["retrain"] = bool(trig)
    return rep_out, hist
