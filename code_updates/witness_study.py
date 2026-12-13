"""Does the second witness earn its place?  Risk-coverage study of the agent's gate.

For every cycle we rank cases by a gate score (low = act alone) and keep the most confident share.
AURC = area under the risk-coverage curve of absolute RUL error (lower = better gate).
Compared gates: the ML's own calibrated band width vs. band width + physics disagreement (PRAMAAN's evidence score).
Conditions: normal (held-out FD001 engines), unseen fault mode (FD001 model on FD003 engines),
and a slowly drifting sensor that the physics witness does not read."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pramaan import config as C                       # noqa: E402
from pramaan.ingest import load_subset, split_units    # noqa: E402

BIG = 25    # an error larger than 25 cycles is "large"


def study(h, gate):
    h = h[h["need"]]
    y = h["rul_cap"].to_numpy()
    p50, lo, hi = h["ml_p50"].to_numpy(), h["ml_p10"].to_numpy(), h["ml_p90"].to_numpy()
    phys = np.minimum(h["phys_p50"].to_numpy(), C.RUL_CAP)
    err = np.abs(p50 - y)
    big = err > BIG
    scores = {"ml_band_only": hi - lo,
              "physics_disagreement_only": np.abs(phys - p50),
              "evidence_score": (hi - lo) / gate["s_w"] + np.abs(phys - p50) / gate["s_g"]}
    res = {"rows": int(len(y)), "ml_mae": float(err.mean()), "ml_band_coverage": float(np.mean((y >= lo) & (y <= hi))),
           "physics_mae": float(np.abs(phys - y).mean()), "large_error_rate": float(big.mean()), "gates": {}}
    for name, s in scores.items():
        o = np.argsort(s, kind="stable")
        cum = np.cumsum(err[o]) / np.arange(1, len(err) + 1)
        g = {"aurc": float(cum.mean())}
        for keep in (0.5, 0.7, 0.8):
            k = int(keep * len(o))
            g[f"mae_keep{int(keep*100)}"] = float(err[o[:k]].mean())
            g[f"large_err_rate_keep{int(keep*100)}"] = float(big[o[:k]].mean())
        flagged = np.zeros(len(o), bool)
        flagged[o[int(0.7 * len(o)):]] = True
        g["large_errors_flagged_at_30pct_review"] = float(flagged[big].mean()) if big.any() else float("nan")
        res["gates"][name] = g
    return res


def main():
    b = joblib.load(ROOT / "outputs" / "FD001" / "bundle.joblib")
    tr1, _, _ = load_subset("FD001", ROOT / "data")
    tr3, _, _ = load_subset("FD003", ROOT / "data")
    sp = split_units(tr1.unit.unique())
    val = tr1[tr1.unit.isin(sp["val"])]
    out = {"description": __doc__.strip(), "conditions": {}}
    h, _, _ = b.predict(val, rows="all", labelled=True)
    out["conditions"]["normal (held-out FD001 engines)"] = study(h, b.gate)
    h, _, _ = b.predict(tr3, rows="all", labelled=True)
    out["conditions"]["unseen fan fault (FD001 model on FD003 engines)"] = study(h, b.gate)
    imp = b.ml.importance()
    s = [x for x in imp.index if x.startswith("s") and x not in C.HPC_SENSORS][0]
    v = val.copy()
    pos = v.groupby("unit").cumcount().to_numpy()
    v[s] = v[s] + np.clip(pos - 60, 0, None) * 0.04 * tr1[s].std()    # calibration drift from cycle 60
    h, _, _ = b.predict(v, rows="all", labelled=True)
    key = f"drifting sensor {C.SENSOR_NAMES[s]} (not read by physics)"
    out["conditions"][key] = study(h, b.gate)
    out["drift_sensor"] = s
    (ROOT / "outputs" / "witness_study.json").write_text(json.dumps(out, indent=2))
    for k, r in out["conditions"].items():
        g = r["gates"]
        print(f"{k}: ML coverage {r['ml_band_coverage']:.2f} | AURC band-only {g['ml_band_only']['aurc']:.2f} "
              f"vs evidence {g['evidence_score']['aurc']:.2f} | large-err@50% {g['ml_band_only']['large_err_rate_keep50']:.3f} "
              f"vs {g['evidence_score']['large_err_rate_keep50']:.3f} | flagged@30% {g['ml_band_only']['large_errors_flagged_at_30pct_review']:.2f} "
              f"vs {g['evidence_score']['large_errors_flagged_at_30pct_review']:.2f}")


if __name__ == "__main__":
    main()
