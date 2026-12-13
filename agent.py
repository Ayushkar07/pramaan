"""Rule-based triage agent (plain Python, no LLM) and work-order generator."""
import json
import math

from . import config as C

RULES = [
    ("R1", "worst = min(phys_rul, ml_p10) <= SEV_CRITICAL", "CRITICAL work order, always auto (safety); tagged 'verify sensors' on suspect data"),
    ("R2", "contested (evidence score > threshold) or bad_data or unseen regime", "send to planner (exception)"),
    ("R3", "ml_p10 <= SEV_HIGH", "HIGH work order"),
    ("R4", "onset or ml_p10 <= SEV_MEDIUM", "MEDIUM inspection work order"),
    ("R5", "otherwise", "LOW: keep monitoring"),
]


def band(v):
    if v <= C.SEV_CRITICAL:
        return "CRITICAL"
    if v <= C.SEV_HIGH:
        return "HIGH"
    if v <= C.SEV_MEDIUM:
        return "MEDIUM"
    return "LOW"


def evidence(r, gate):
    """Cross-examination score E = band width / s_w + |physics - ML| / s_g  (lower = stronger agreement).
    s_w, s_g and the threshold come from calibration engines and are versioned with the model."""
    phys = min(r["phys_p50"], C.RUL_CAP)
    width = r["ml_p90"] - r["ml_p10"]
    gap = abs(phys - r["ml_p50"])
    return width / gate["s_w"] + gap / gate["s_g"], width, gap, phys


def cross_examine(r, gate):
    """Corroborated when the calibrated band is narrow and the two witnesses agree (E <= threshold).
    Only enforced in the actionable zone: if both witnesses say the engine is far from failure,
    disagreement cannot change the action."""
    E, width, gap, phys = evidence(r, gate)
    actionable = min(phys, r["ml_p10"]) <= C.SEV_MEDIUM
    ok = (E <= gate["e_max"]) or not actionable
    reasons = []
    if not ok:
        reasons.append(f"evidence score {E:.2f} > {gate['e_max']:.2f} (band {width:.0f} cyc, physics {phys:.0f} vs ML {r['ml_p50']:.0f})")
    return ok, reasons, E


def triage(r, gate):
    """r: mapping with ml_p10, ml_p50, ml_p90, phys_p50, onset_flag, bad_data, regime_ok."""
    corroborated, why, E = cross_examine(r, gate)
    phys = min(r["phys_p50"], C.RUL_CAP)
    worst = min(phys, r["ml_p10"])
    bad = bool(r.get("bad_data", False))
    unseen = not bool(r.get("regime_ok", True))
    if worst <= C.SEV_CRITICAL:
        sev, route, rule = "CRITICAL", "AUTO", "R1"
        if bad or unseen:      # never hold back a CRITICAL alert, but say the evidence is suspect
            why.append("sensor integrity check: " + ("data quality below threshold" if bad else "operating regime not seen in training")
                       + "; verify sensors before removing the engine")
    elif (not corroborated) or bad or unseen:
        sev, route, rule = band(r["ml_p10"]), "PLANNER", "R2"
        if bad:
            why.append("data quality below threshold")
        if unseen:
            why.append("operating regime not seen in training")
    elif r["ml_p10"] <= C.SEV_HIGH:
        sev, route, rule = "HIGH", "AUTO", "R3"
    elif r.get("onset_flag", False) or r["ml_p10"] <= C.SEV_MEDIUM:
        sev, route, rule = "MEDIUM", "AUTO", "R4"
    else:
        sev, route, rule = "LOW", "MONITOR", "R5"
    return {"severity": sev, "route": route, "rule": rule, "corroborated": bool(corroborated),
            "evidence": round(float(E), 3), "reasons": "; ".join(why)}


TASKS = {
    "HPC": "HPC borescope inspection; check compressor blade erosion/fouling",
    "FAN": "Fan module inspection; check fan blade damage/imbalance",
}


def suggest_task(drivers):
    names = [s for s, _ in drivers]
    hpc = sum(s in C.HPC_SENSORS for s in names)
    fan = sum(s in C.FAN_SENSORS for s in names)
    return TASKS["FAN"] if fan > hpc else TASKS["HPC"]


def work_order(r, decision, drivers, subset, versions):
    """Builds the structured work order for one engine (AUTO orders and planner cases)."""
    due = max(0, int(math.floor(min(r["ml_p10"], min(r["phys_p50"], C.RUL_CAP)) - C.LEAD_CYCLES)))
    drv = [{"sensor": s, "name": C.SENSOR_NAMES.get(s, s),
            "effect_on_rul": round(v, 1), "direction": "pulls RUL down" if v < 0 else "pushes RUL up"}
           for s, v in drivers]
    return {
        "work_order_id": f"WO-{subset}-{int(r['unit']):04d}-{int(r['cycle'])}",
        "engine": int(r["unit"]), "subset": subset, "at_cycle": int(r["cycle"]),
        "status": "RAISED" if decision["route"] == "AUTO" else "AWAITING_PLANNER",
        "severity": decision["severity"], "rule_fired": decision["rule"],
        "due_in_cycles": due,
        "rul_band_cycles": {"p10": round(r["ml_p10"], 1), "p50": round(r["ml_p50"], 1), "p90": round(r["ml_p90"], 1)},
        "physics_rul_cycles": {"p10": round(r["phys_p10"], 1), "p50": round(r["phys_p50"], 1), "p90": round(r["phys_p90"], 1),
                               "status": r["phys_status"]},
        "corroborated": decision["corroborated"], "evidence_score": decision["evidence"],
        "exception_reasons": decision["reasons"],
        "evidence_check": ("verify sensors first: CRITICAL raised on suspect data"
                           if decision["rule"] == "R1" and (bool(r.get("bad_data", False)) or not bool(r.get("regime_ok", True))) else "ok"),
        "top_drivers": drv,
        "suggested_task": suggest_task(drivers),
        "data_quality": round(float(r.get("dq_recent", 1.0)), 3),
        "trace": versions,
    }


def dumps(wo):
    return json.dumps(wo, indent=2)
