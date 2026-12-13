# PRAMAAN: evidence-gated self-healing maintenance

Team Orca, IIT Patna · Tata Elxsi TELIPORT Season 4 · Case Study 1 (Predictive maintenance for a connected fleet)

**Live prototype:** https://pramaan-orca.streamlit.app

Two complementary witnesses estimate every engine's remaining useful life (RUL):

* **Physics witness:** an HPC Health Index (T30, T50, Ps30, phi) and the damage law dD/dt = βD.
  The fleet prior on β is updated per engine (Bayesian linear regression with a forgetting factor).
* **Data witness:** quantile gradient boosting (LightGBM) on rolling-window features. Bands are calibrated
  by conformalized quantile regression (Mondrian, per risk zone, calibrated on out-of-fold predictions), and TreeSHAP names the sensor drivers.

A rule-based triage agent (plain Python, no LLM) cross-examines the two witnesses. Agreement plus a narrow band
means the work order is raised automatically. Disagreement, bad data or an unseen regime sends the case to a
human planner. CRITICAL is never held back.

## Run it

```bash
pip install -r requirements-train.txt   # training + MLflow (requirements.txt is the lighter set the hosted console uses)
# put the NASA C-MAPSS files (train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt) in ./data
python run.py                 # all four subsets: clean -> features -> witnesses -> agent -> work orders -> MLflow
python retrain_demo.py        # monitor -> drift trigger -> retrain challenger -> champion/challenger gate -> promote
python stress_test.py FD001   # corrupted feed: gaps, spikes, noise
python witness_study.py       # does the physics witness earn its place?
python extras.py              # baselines, ablation, drift heatmap, data-quality report, registry export
streamlit run dashboard/app.py
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db   # optional: raw MLflow UI
```

## Layout

| File | Stage |
|---|---|
| `pramaan/ingest.py` | schema checks, regime clustering, flat-sensor removal, range checks, short-gap fill (≤ 3 cycles), long-gap flags, EWMA |
| `pramaan/features.py` | rolling mean / std / slope over 5, 15 and 30 cycles; self-baseline drift (vectorised, causal) |
| `pramaan/onset.py` | Mahalanobis distance from each engine's own baseline + CUSUM change-point |
| `pramaan/physics.py` | Health Index, damage law, Bayesian fleet prior, RUL distribution |
| `pramaan/ml.py` | quantile LightGBM, out-of-fold conformalized quantile regression (Mondrian), TreeSHAP drivers |
| `pramaan/agent.py` | evidence score, triage rules R1–R5, work-order JSON |
| `pramaan/monitor.py` | PSI drift, witness-disagreement rate, coverage, retrain triggers |
| `pramaan/tracking.py` | MLflow tracking, pyfunc model, registry aliases (champion / challenger / previous) |
| `run.py` | one command, end to end |
| `retrain_demo.py` | retraining flow |
| `extras.py` | baselines (linear, random forest), ablation, drift heatmap, data-quality report |
| `dashboard/app.py` | fleet console (10 pages, see below) |

All thresholds are in `pramaan/config.py`. Splits are grouped by engine (80 % fit, 20 % held-out replay). The official
NASA test sets are used only for the reported numbers.

## Fleet console (dashboard)

| Page | What it shows |
|---|---|
| Fleet overview | all 707 engines of the 4 fleets as a health map, headline results |
| Live replay | held-out engines fly cycle by cycle; the agent raises work orders and pulls engines into the shop (play / pause / scrub) |
| Engine deep-dive | both witnesses over an engine's life, the rule path R1–R5 the agent followed, the work order (downloadable JSON) |
| Planner queue | contested cases with approve / inspect / monitor buttons; decisions are logged for retraining |
| Try it yourself | runs the real pipeline live on one engine; break its feed (missing data, spikes, noise, blackout, drifting sensor) or upload a file |
| Maintenance & value | run-to-failure vs fixed-interval vs PRAMAAN (cost, failures, life used, adjustable assumptions), engine-change plan, spare-parts forecast |
| Agent what-if | move the thresholds and review budget; see autonomy vs risk on held-out engines |
| Model report card | predicted vs true, error by zone, honesty of the ranges, baselines, ablation, published results, the witness study |
| Data quality | flight-condition clusters, raw vs cleaned signals, sensor importance, imbalance |
| MLOps | retraining story, champion / challenger / previous with one-click rollback (MLflow aliases), drift heatmap |

## Hosted copy: repository layout

The hosted console was uploaded through the GitHub web page in batches, so trained models and outputs sit in
`upload_1/ ... upload_9/` (each mirrors the project tree, e.g. `upload_5/outputs/FD004/...`). On start-up,
`dashboard/app.py` copies these into place (later batches overwrite earlier ones) before anything is imported.
In a fresh local clone you can instead run `python run.py && python retrain_demo.py && python extras.py`
to regenerate `outputs/` from the NASA data.
