"""Central configuration for PRAMAAN. Every threshold used by the pipeline lives here."""

# --- data ---------------------------------------------------------------
COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
SETTINGS = ["os1", "os2", "os3"]
SENSORS = [f"s{i}" for i in range(1, 22)]

SENSOR_NAMES = {
    "s1": "T2", "s2": "T24", "s3": "T30", "s4": "T50", "s5": "P2", "s6": "P15",
    "s7": "P30", "s8": "Nf", "s9": "Nc", "s10": "epr", "s11": "Ps30", "s12": "phi",
    "s13": "NRf", "s14": "NRc", "s15": "BPR", "s16": "farB", "s17": "htBleed",
    "s18": "Nf_dmd", "s19": "PCNfR_dmd", "s20": "W31", "s21": "W32",
}

# --- cleaning -----------------------------------------------------------
FFILL_LIMIT = 3          # fill gaps of <= 3 cycles within an engine; longer gaps stay NaN and are flagged
RANGE_SIGMA = 8.0        # physical-range check: |z| beyond this (per regime) is treated as a spike -> NaN
EWMA_ALPHA = 0.3         # noise smoothing
DQ_MIN = 0.9             # data-quality score below this marks the record as bad data

# --- features -------------------------------------------------------------
WINDOWS = (5, 15, 30)
BASELINE_CYCLES = 15     # each engine's own healthy baseline = mean of its first 15 cycles

# --- labels ---------------------------------------------------------------
RUL_CAP = 125            # piecewise-linear target
NEAR_FAILURE_RUL = 50    # rows with true RUL below this get extra weight (mild imbalance)
NEAR_FAILURE_WEIGHT = 2.0

# --- splits (grouped by engine, no leakage) --------------------------------
SPLIT = {"fit": 0.8, "val": 0.2}   # val engines are never used for fitting or calibration
CV_FOLDS = 5             # cross-conformal (CV+): out-of-fold predictions calibrate the bands
SEED = 42

# --- onset detector -------------------------------------------------------
HEALTHY_CYCLES = 50      # cycles (after baseline) treated as healthy when fitting the covariance
CUSUM_K_Q = 0.95         # CUSUM reference value = this quantile of healthy distances
CUSUM_H = 8.0            # CUSUM alarm threshold

# --- physics witness --------------------------------------------------------
HPC_SENSORS = ["s3", "s4", "s11", "s12"]     # T30, T50, Ps30 rise; phi falls
FAN_SENSORS = ["s8", "s13", "s15"]           # Nf, NRf, BPR (used only for the task suggestion)
HI_HEALTHY_CYCLES = 30   # HI target = 1 for the first 30 cycles of each training engine
HI_FAILED_RUL = 10       # HI target = 0 for the last 10 cycles
PHYS_SAMPLES = 1000
PHYS_FORGET = 0.9        # forgetting factor of the recursive Bayesian update (1.0 = none)
PHYS_PHI = None          # damage offset; None = choose by profile likelihood on training engines
PHYS_MAX_RUL = 400
PHYS_DF_Q = 0.25         # failure threshold = this quantile of fleet damage at failure

# --- data witness ----------------------------------------------------------
QUANTILES = (0.1, 0.5, 0.9)
ALPHA_LO = 0.10          # conformal: P(true RUL < lower bound) <= 10 %
ALPHA_HI = 0.10          # conformal: P(true RUL > upper bound) <= 10 %
LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)

# --- triage agent ------------------------------------------------------------
RULES_VERSION = "2.0"
SEV_CRITICAL = 15
SEV_HIGH = 40
SEV_MEDIUM = 80
REVIEW_BUDGET = 0.20     # in normal operation the planner sees ~20 % of actionable cases (sets the evidence threshold)
LEAD_CYCLES = 5          # logistics buffer: due-in = P10 - lead
COST_RATIO = 9           # a missed failure costs ~9x one cycle of wasted life -> plan at P10

# --- monitoring / retraining -----------------------------------------------
PSI_ALERT = 0.2
PSI_FEATURE_SHARE = 0.2  # retrain if > 20 % of monitored features drift
COVERAGE_MIN = 0.70
DISAGREE_DELTA = 0.10    # retrain if disagreement rate rises > 10 points above the reference
NEW_ENGINES_MIN = 20     # or if >= 20 new run-to-failure engines arrived
