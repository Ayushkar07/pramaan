"""Robustness: corrupt the FD001 test feed (dropouts, 5-8 cycle gaps, spikes, extra noise) and re-run the champion.
Shows that missing data is handled (short gaps filled, long gaps flagged, spikes caught) and that bad data is routed to
the planner instead of being trusted."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pramaan.evaluate import snapshot_metrics          # noqa: E402
from pramaan.ingest import load_subset, corrupt        # noqa: E402


def main(sub="FD001"):
    bundle = joblib.load(ROOT / "outputs" / sub / "bundle.joblib")
    _, test, rul = load_subset(sub, ROOT / "data")
    res = {}
    for name, raw in (("clean", test), ("corrupted", corrupt(test, seed=7)),
                      ("heavily corrupted", corrupt(test, seed=8, missing=0.15, gap_frac=0.15, spike=0.03, noise_mult=2.0))):
        h, _, rep = bundle.predict(raw, rul, rows="last")
        last = h[h["need"]]
        m = snapshot_metrics(last)
        res[name] = {"input_missing_values": rep["missing_values_in"], "spikes_caught": rep["range_violations"],
                     "values_filled_short_gaps": rep["values_filled"], "values_left_missing_long_gaps": rep["values_left_missing"],
                     "engines_flagged_bad_data_now": int(last["bad_data"].sum()),
                     "rmse": round(m["rmse"], 2), "nasa_score": round(m["nasa_score"], 1), "coverage_80": m["coverage_80"],
                     "planner_rate": m["route_planner"], "missed_urgent": m["missed_urgent"],
                     "critical_caught": f"{m['critical_caught_auto']}/{m['true_critical']}"}
        print(name, json.dumps(res[name]))
    (ROOT / "outputs" / sub / "stress_test.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
