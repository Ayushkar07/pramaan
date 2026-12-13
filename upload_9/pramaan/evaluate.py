"""Metrics: accuracy, calibration, gate quality, agent decisions, lifetime replay, decision cost."""
import numpy as np
import pandas as pd

from . import config as C
from .agent import band

SEVS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]


def nasa_score(pred, true):
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


def snapshot_metrics(last):
    """last: one row per engine (current state) with true rul."""
    y = last["rul"].to_numpy()
    yc = np.minimum(y, C.RUL_CAP)
    p50, lo, hi = last["ml_p50"].to_numpy(), last["ml_p10"].to_numpy(), last["ml_p90"].to_numpy()
    phys = np.minimum(last["phys_p50"].to_numpy(), C.RUL_CAP)
    m = {
        "engines": int(len(last)),
        "rmse": rmse(p50, yc), "rmse_uncapped_truth": rmse(p50, y), "mae": float(np.mean(np.abs(p50 - yc))),
        "nasa_score": nasa_score(p50, yc), "nasa_score_per_engine": nasa_score(p50, yc) / len(last),
        "nasa_score_uncapped_truth": nasa_score(p50, y),
        "coverage_80": float(np.mean((yc >= lo) & (yc <= hi))),
        "coverage_80_uncapped_truth": float(np.mean((y >= lo) & (y <= hi))),
        "below_p10": float(np.mean(yc < lo)), "above_p90": float(np.mean(yc > hi)),
        "band_width_mean": float(np.mean(hi - lo)),
        "physics_rmse": rmse(phys, yc),
    }
    cor = last["corroborated"].astype(bool).to_numpy()
    m["corroborated_share"] = float(cor.mean())
    m["rmse_corroborated"] = rmse(p50[cor], yc[cor])
    m["rmse_contested"] = rmse(p50[~cor], yc[~cor])
    m["n_contested"] = int((~cor).sum())
    big = np.abs(p50 - yc) > 25
    m["big_errors"] = int(big.sum())
    m["big_errors_auto"] = int((big & (last["route"].to_numpy() != "PLANNER")).sum())
    for r in ("AUTO", "PLANNER", "MONITOR"):
        m[f"route_{r.lower()}"] = float((last["route"] == r).mean())
    m["human_touch_rate"] = m["route_planner"]
    true_sev = np.array([band(v) for v in y])
    pred_sev = last["severity"].to_numpy()
    route = last["route"].to_numpy()
    urgent = true_sev == "CRITICAL"
    m["true_critical"] = int(urgent.sum())
    m["critical_caught_auto"] = int((urgent & (pred_sev == "CRITICAL")).sum())
    m["critical_caught_high_or_planner"] = int((urgent & (pred_sev != "CRITICAL") & ((pred_sev == "HIGH") | (route == "PLANNER"))).sum())
    m["missed_urgent"] = int((urgent & np.isin(pred_sev, ["MEDIUM", "LOW"]) & (route != "PLANNER")).sum())
    m["early_pull_critical_true_gt40"] = int(((pred_sev == "CRITICAL") & (y > C.SEV_HIGH)).sum())
    auto = route == "AUTO"
    m["auto_severity_exact"] = float(np.mean(pred_sev[auto] == true_sev[auto])) if auto.any() else float("nan")
    order = {s: i for i, s in enumerate(SEVS)}
    m["auto_severity_within1"] = float(np.mean([abs(order[a] - order[b]) <= 1 for a, b in zip(pred_sev[auto], true_sev[auto])])) if auto.any() else float("nan")
    # decision cost (newsvendor): 9 per cycle of running past failure, 1 per cycle of wasted life
    for name, q in (("p10", lo), ("p50", p50), ("p90", hi)):
        m[f"cost_plan_at_{name}"] = float(np.mean(C.COST_RATIO * np.clip(q - yc, 0, None) + np.clip(yc - q, 0, None)))
    return m


def confusion(last):
    true_sev = [band(v) for v in last["rul"]]
    return pd.crosstab(pd.Series(true_sev, name="true"), pd.Series(last["severity"].to_numpy(), name="predicted")).reindex(
        index=SEVS, columns=SEVS, fill_value=0)


def lifetime_metrics(hist):
    """hist: every cycle of run-to-failure engines (validation). Replays the agent through each life."""
    leads, leads_high, missed, false_crit, planner_share = [], [], 0, 0, []
    for u, g in hist.groupby("unit"):
        g = g[g["need"]]
        crit = g[g["severity"] == "CRITICAL"]
        if len(crit):
            leads.append(float(crit["rul"].iloc[0]))
            if crit["rul"].iloc[0] > C.SEV_HIGH:
                false_crit += 1
        else:
            missed += 1
        hi = g[g["severity"].isin(["CRITICAL", "HIGH"])]
        if len(hi):
            leads_high.append(float(hi["rul"].iloc[0]))
        planner_share.append(float((g["route"] == "PLANNER").mean()))
    L = np.array(leads) if leads else np.array([np.nan])
    return {
        "engines": int(hist["unit"].nunique()),
        "failures_without_critical_alert": int(missed),
        "critical_lead_min": float(np.nanmin(L)), "critical_lead_median": float(np.nanmedian(L)),
        "critical_lead_max": float(np.nanmax(L)),
        "critical_issued_too_early_gt40": int(false_crit),
        "high_or_worse_lead_median": float(np.median(leads_high)) if leads_high else float("nan"),
        "planner_share_of_cycles": float(np.mean(planner_share)),
        "rows_coverage_80": float(np.mean((hist["rul_cap"] >= hist["ml_p10"]) & (hist["rul_cap"] <= hist["ml_p90"]))),
        "rows_rmse": rmse(hist["ml_p50"], hist["rul_cap"]),
    }


def psi(ref, cur, bins=10):
    ref = np.asarray(ref, float); cur = np.asarray(cur, float)
    ref = ref[np.isfinite(ref)]; cur = cur[np.isfinite(cur)]
    if len(ref) < 50 or len(cur) < 50:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))
