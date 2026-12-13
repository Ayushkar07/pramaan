"""Data quality: what arrives, what the cleaning stage does, and why it matters."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, EXT, OUT, ROOT, NAVY, BLUE, ORANGE, TEAL, GREY, current_subset, kpis, load_bundle, load_json, note, page_title, show,
                    style, SUBSET_DESC)
from pramaan.ingest import read_raw

sub = current_subset()
dq = (load_json(EXT / "data_quality.json") or {}).get(sub)
bnd = load_bundle(sub)
page_title(f"Data quality · {sub}", f"{SUBSET_DESC[sub]}. What arrives from the engines, what the cleaning stage does to it, and why each step is there.")
if dq is None or bnd is None:
    st.error("Run `python run.py` and `python extras.py` first.")
    st.stop()


@st.cache_data(show_spinner=False)
def train_raw(sub):
    return read_raw(ROOT / "data" / f"train_{sub}.txt")


try:
    tr = train_raw(sub)
except FileNotFoundError:
    tr = None

ct = dq["clean_report_test"]
kpis([("Training engines", f"{dq['train_engines']}", f"{dq['train_rows']:,} cycles of data", ""),
      ("Test engines", f"{dq['test_engines']}", f"{dq['test_rows']:,} cycles", ""),
      ("Flight conditions", f"{len(dq['regimes'])}", "found by clustering the 3 settings", ""),
      ("Sensors used", f"{len(dq['sensors_kept'])} of 21", f"{len(dq['sensors_dropped'])} dropped: flat, no information", ""),
      ("Schema & range checks", "passed", f"{ct['duplicates_dropped']} duplicates · {ct['range_violations']} out of range", "good")])

t1, t2, t3, t4 = st.tabs(["✈️ Flight conditions", "🧹 Raw vs cleaned", "📡 Sensors", "⚖️ Imbalance"])
with t1:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        if tr is not None and len(dq['regimes']) > 1:
            smp = tr.sample(min(6000, len(tr)), random_state=1)
            reg, _ = bnd.cleaner.regime(smp)
            fig = go.Figure()
            pal = [NAVY, BLUE, ORANGE, TEAL, "#4F5BD5", "#C62828"]
            for k in sorted(set(reg)):
                d = smp[reg == k]
                fig.add_scatter3d(x=d.os1, y=d.os2, z=d.os3, mode="markers", marker=dict(size=7, color=pal[k % 6]), name=f"condition {k + 1}")
            fig.update_layout(scene=dict(xaxis_title="altitude setting", yaxis_title="Mach setting", zaxis_title="throttle (TRA)"))
            show(style(fig, 420, "Every cycle's operating settings, coloured by the flight condition it was assigned"))
        else:
            st.info("This fleet flies a single flight condition: the three settings only vary by tiny measurement noise. "
                    "Pick FD002 or FD004 in the sidebar to see the six flight conditions separated in 3-D.")
    with c2:
        R = pd.DataFrame(dq["regimes"])
        R["share"] = R.rows / R.rows.sum()
        st.dataframe(R.assign(regime=R.regime + 1).rename(columns={"regime": "condition", "altitude_kft": "altitude (kft)", "tra": "throttle"})
                     .style.format({"altitude (kft)": "{:.1f}", "mach": "{:.2f}", "throttle": "{:.0f}", "share": "{:.0%}"}), hide_index=True, width="stretch")
        if len(R) > 1:
            st.markdown("**Why this matters.** A sensor reading at cruise and at take-off can differ more than a healthy engine differs from a worn one. "
                        "Each reading is therefore compared only with readings from the same flight condition (z-score per condition).")
        else:
            st.markdown("**One flight condition.** All engines fly the same condition, so readings are directly comparable. "
                        "The same code still checks for new conditions, and sends an engine to a human if it sees one it was never trained on.")

with t2:
    if tr is not None:
        a, b = st.columns(2)
        u = a.selectbox("Engine", sorted(tr.unit.unique()), index=0)
        s = b.selectbox("Sensor", dq["sensors_kept"], index=dq["sensors_kept"].index("s11") if "s11" in dq["sensors_kept"] else 0,
                        format_func=lambda x: f"{x} · {C.SENSOR_NAMES[x]}")
        e = tr[tr.unit == u].sort_values("cycle").reset_index(drop=True)
        df, _ = bnd.cleaner.transform(e)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=e.cycle, y=e[s], mode="lines", line=dict(color=GREY, width=1)))
            show(style(fig, 300, f"Raw {C.SENSOR_NAMES[s]}: what the engine sends", legend_bottom=False, xaxis_title="cycle"))
        with c2:
            fig = go.Figure(go.Scatter(x=df.cycle, y=df[f"z_{s}"], mode="lines", line=dict(color=NAVY, width=1.8)))
            show(style(fig, 300, f"Cleaned {C.SENSOR_NAMES[s]}: per-condition score, smoothed", legend_bottom=False, xaxis_title="cycle",
                       yaxis_title="standard deviations from normal"))
        note("Steps, in order: schema check → flight-condition clustering → drop flat sensors → z-score within each condition → "
             "readings beyond 8σ treated as spikes → gaps of ≤ 3 cycles filled, longer gaps left empty and flagged → smoothing (EWMA, α = 0.3) → "
             "data-quality score; below 90% the engine goes to a human.")
    st.markdown("**Cleaning under a corrupted feed (stress test on the FD001 test set)**")
    stf = load_json(OUT / "FD001" / "stress_test.json")
    if stf:
        T = pd.DataFrame(stf).T
        st.dataframe(T.rename(columns=lambda c: c.replace("_", " ")).style.format(precision=2), width="stretch")
        st.caption("Break a feed yourself on the Try it yourself page.")

with t3:
    ex = dq["share_of_variation_from_flight_condition"]
    X = pd.DataFrame({"sensor": list(ex), "share": list(ex.values())})
    X["name"] = X.sensor.map(C.SENSOR_NAMES)
    imp = pd.read_csv(OUT / sub / "sensor_importance.csv", index_col=0).gain
    X["importance"] = X.sensor.map(imp / imp.drop("age", errors="ignore").sum()).fillna(0)
    c1, c2 = st.columns(2)
    with c1:
        X2 = X.sort_values("importance")
        fig = go.Figure(go.Bar(y=X2.sensor + " · " + X2.name, x=X2.importance, orientation="h", marker_color=NAVY,
                               text=[f"{v:.0%}" for v in X2.importance], textposition="outside"))
        show(style(fig, 420, "Which sensors the model leans on", legend_bottom=False, xaxis_tickformat=".0%", xaxis_range=[0, X2.importance.max() * 1.25]))
    with c2:
        X3 = X.sort_values("share")
        fig = go.Figure(go.Bar(y=X3.sensor + " · " + X3.name, x=X3.share, orientation="h", marker_color=ORANGE,
                               text=[f"{v:.0%}" for v in X3.share], textposition="outside"))
        show(style(fig, 420, "How much of each raw sensor is just the flight condition", legend_bottom=False, xaxis_tickformat=".0%", xaxis_range=[0, 1.15]))
    st.markdown("**Dropped sensors:** " + ", ".join(f"{s} ({C.SENSOR_NAMES[s]})" for s in dq["sensors_dropped"]) +
                " — constant within every flight condition, so they carry no wear information.")

with t4:
    life = np.array(dq["lifetimes"])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=life, nbinsx=25, marker_color=BLUE))
        fig.add_vline(x=dq["lifetime_cycles"]["p10"], line=dict(color=ORANGE, dash="dash"), annotation_text="10% have failed by here")
        show(style(fig, 300, "How long training engines lasted", legend_bottom=False, xaxis_title="cycles to failure", yaxis_title="engines"))
    with c2:
        rows_total = int(life.sum())
        near = int(np.minimum(life, C.NEAR_FAILURE_RUL).sum())
        fig = go.Figure(go.Pie(labels=[f"near failure (RUL < {C.NEAR_FAILURE_RUL})", "healthier"], values=[near, rows_total - near], hole=.55,
                               marker_colors=[ORANGE, "#C9D7E6"], textinfo="percent"))
        show(style(fig, 300, "Training rows: the rare, important part", legend_bottom=True))
    note(f"Only about {near / rows_total:.0%} of training rows are close to failure, yet those are the decisions that matter. "
         f"They get ×{C.NEAR_FAILURE_WEIGHT:.0f} weight in training (mild imbalance handling), and the target is capped at {C.RUL_CAP} cycles because "
         "early in life nothing in the sensors tells you whether 150 or 250 cycles remain.")
