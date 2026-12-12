"""Try it yourself: run the real pipeline live on one engine, optionally after breaking its sensor feed."""
import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, ROOT, NAVY, BLUE, ORANGE, GREY, SEV_COL, ROUTE_LBL, current_subset, load_bundle, page_title, show, style, tag)
from pramaan.agent import work_order
from pramaan.ingest import read_raw

sub = current_subset()
page_title(f"Try it yourself · {sub}",
           "This page runs the real pipeline live (clean → features → two witnesses → agent) on one engine. "
           "Break its sensor feed with the sliders and watch how the cleaning and the agent react.")

bnd = load_bundle(sub)
if bnd is None:
    st.error("Model bundle not found. Run `python run.py` first.")
    st.stop()


@st.cache_data(show_spinner=False)
def test_data(sub):
    test = read_raw(ROOT / "data" / f"test_{sub}.txt")
    rul = pd.read_csv(ROOT / "data" / f"RUL_{sub}.txt", sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    return test, rul


src = st.radio("Engine data", ["NASA test engine", "Upload my own file"], horizontal=True)
if src == "NASA test engine":
    try:
        test, rul = test_data(sub)
    except FileNotFoundError:
        st.error("NASA data files not found in ./data. Put test_FD00x.txt and RUL_FD00x.txt there, or upload a file.")
        st.stop()
    lengths = test.groupby("unit").cycle.max()
    a, b = st.columns([1, 2])
    if st.session_state.get("t_eng_sub") != sub or st.session_state.get("t_eng") not in lengths.index:
        st.session_state.t_eng, st.session_state.t_eng_sub = int(lengths.index[int(np.argmin(rul))]), sub
    u = a.selectbox("Engine", lengths.index.tolist(), key="t_eng", format_func=lambda x: f"engine {x} · {lengths[x]} cycles flown")
    raw = test[test.unit == u].sort_values("cycle").reset_index(drop=True)
    true_end = int(rul[u - 1])
else:
    st.caption("Space-separated text in NASA C-MAPSS format: 26 columns (unit, cycle, 3 settings, 21 sensors), one row per cycle.")
    up = st.file_uploader("Sensor file", type=["txt", "csv"])
    if up is None:
        st.info("Upload a file, or switch back to a NASA test engine.")
        st.stop()
    try:
        allraw = read_raw(io.StringIO(up.getvalue().decode()))
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        st.stop()
    u = st.selectbox("Engine in your file", sorted(allraw.unit.unique()))
    raw = allraw[allraw.unit == u].sort_values("cycle").reset_index(drop=True)
    true_end = None

n = len(raw)
if n < 20:
    st.warning("Need at least 20 cycles of history for this engine.")
    st.stop()

st.markdown("#### Break the sensor feed")
DRIFT_OPTS = ["none"] + [f"{s} ({C.SENSOR_NAMES[s]})" for s in bnd.cleaner.sensors]
DEFAULTS = {"t_miss": 0, "t_spike": 0, "t_noise": 1.0, "t_black": 0, "t_drift": "none", "t_dmag": 4.0}
for k, v0 in DEFAULTS.items():
    st.session_state.setdefault(k, v0)
if st.session_state.t_drift not in DRIFT_OPTS:
    st.session_state.t_drift = "none"


def preset(eng=None, **kw):
    for k, v0 in DEFAULTS.items():
        st.session_state[k] = kw.get(k, v0)
    if eng is not None and src == "NASA test engine":
        st.session_state.t_eng = eng


DRIFT_DEMO = {"FD001": 6}   # a healthy engine: a drifting Nc sensor fools the ML witness, the physics witness disagrees -> planner


nc = next((o for o in DRIFT_OPTS if o.startswith("s9 ")), DRIFT_OPTS[-1])
p1, p2, p3, p4 = st.columns(4)
p1.button("🌧️ Noisy, patchy feed", width="stretch", on_click=preset, kwargs=dict(t_miss=15, t_spike=2, t_noise=2.0))
p2.button("📉 Sensor drifting out of calibration", width="stretch", on_click=preset, kwargs=dict(t_drift=nc, t_dmag=6.0, eng=DRIFT_DEMO.get(sub)))
p3.button("📴 Feed goes silent", width="stretch", on_click=preset, kwargs=dict(t_black=10))
p4.button("✨ Clean feed", width="stretch", on_click=preset)
s1, s2, s3 = st.columns(3)
miss = s1.slider("Missing readings", 0, 30, format="%d%%", key="t_miss", help="random dropouts across all sensors")
spike = s1.slider("Spikes", 0, 5, format="%d%%", key="t_spike", help="readings replaced by values 20 standard deviations away")
noise = s2.slider("Extra noise", 1.0, 3.0, step=0.25, format="×%.2f", key="t_noise", help="sensor noise multiplied")
blackout = s2.slider("Blackout before 'now'", 0, 12, format="%d cycles", key="t_black", help="the whole feed goes silent for this many cycles just before the last reading")
drift_s = s3.selectbox("Drifting sensor", DRIFT_OPTS, key="t_drift", help="a sensor slowly going out of calibration")
drift_mag = s3.slider("Drift size by the end", 0.0, 8.0, step=0.5, format="%.1f σ", key="t_dmag", disabled=drift_s == "none")
cut = st.slider("Look at the engine at cycle", 21, n, n, help="move left to see what the agent said earlier in this engine's life")
seed = 11


def breaks(df):
    rng = np.random.default_rng(seed)
    df = df.copy()
    sens = [s for s in C.SENSORS if df[s].std() > 1e-9]
    X = df[sens].to_numpy(float)
    sd = np.maximum(df[sens].std().to_numpy(), 1e-9)
    if noise > 1:
        X = X + rng.normal(0, 1, X.shape) * sd * np.sqrt(noise ** 2 - 1) * 0.5
    if drift_s != "none":
        s = drift_s.split(" ")[0]
        j = sens.index(s) if s in sens else None
        if j is not None:
            start = int(len(X) * 0.4)
            ramp = np.clip((np.arange(len(X)) - start) / max(1, len(X) - start), 0, None)
            X[:, j] = X[:, j] + ramp * drift_mag * sd[j]
    if miss:
        X[rng.random(X.shape) < miss / 100] = np.nan
    if spike:
        k = int(spike / 100 * X.size)
        idx = rng.integers(0, X.shape[0], k), rng.integers(0, X.shape[1], k)
        X[idx] = X[idx] + rng.choice([-1, 1], k) * 20 * sd[idx[1]]
    if blackout:
        X[-blackout:, :] = np.nan
    df[sens] = X
    return df


broken_any = bool(miss or spike or noise > 1 or blackout or drift_s != "none")
clean_in = raw[raw.cycle <= cut].copy()
chaos_in = breaks(raw)[raw.cycle <= cut] if broken_any else clean_in


def run(df):
    t0 = time.time()
    out, F, rep = bnd.predict(df, rows="all")
    drv, _ = bnd.ml.drivers(F.iloc[[-1]])
    return out, F, rep, drv[0], time.time() - t0


with st.spinner("Running the pipeline…"):
    o_clean, F_clean, rep_clean, drv_clean, t_clean = run(clean_in)
    o_ch, F_ch, rep_ch, drv_ch, t_ch = run(chaos_in) if broken_any else (o_clean, F_clean, rep_clean, drv_clean, t_clean)

truth = None if true_end is None else (n - cut) + true_end
st.success(f"Pipeline ran live in {t_clean + (t_ch if broken_any else 0):.1f} s · {F_clean.shape[1]} features per cycle · model {bnd.subset} v{bnd.version or 1}")


def card(col, title, o, rep, drv):
    r = o.iloc[-1]
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}** &nbsp; {tag(r.severity)} &nbsp; {ROUTE_LBL[r.route]} · rule `{r.rule}`", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("ML witness", f"{r.ml_p50:.0f}", help="median RUL, cycles")
            m1.caption(f"80% range {r.ml_p10:.0f}–{r.ml_p90:.0f}")
            m2.metric("Physics", f"{min(r.phys_p50, 999):.0f}" if np.isfinite(r.phys_p50) else "–")
            m2.caption(str(r.phys_status))
            m3.metric("Data quality", f"{r.dq_recent:.0%}")
            m3.caption(f"evidence {r.evidence:.2f}")
            if isinstance(r.reasons, str) and r.reasons:
                st.warning(r.reasons)
            st.caption(f"Cleaning: {rep.get('spikes_removed', rep.get('range_violations', 0))} spikes removed · "
                       f"{rep.get('values_filled', 0)} short gaps filled · {rep.get('values_left_missing', 0)} values left missing (long gaps flagged)")
            st.caption("Drivers: " + ", ".join(f"{C.SENSOR_NAMES.get(s, s)} ({v:+.0f})" for s, v in drv))


c1, c2 = st.columns(2)
card(c1, "Clean feed", o_clean, rep_clean, drv_clean)
if broken_any:
    card(c2, "Broken feed", o_ch, rep_ch, drv_ch)
else:
    with c2:
        st.info("Move any slider above to break the feed and compare.")
if truth is not None:
    st.caption(f"Benchmark truth: this engine really had **{truth} cycles** left at cycle {cut} (the pipeline never sees this).")

fig = go.Figure()
for o, nm, colr, dash in ((o_clean, "clean", BLUE, "solid"), (o_ch, "broken feed", "#E8642A", "dot")):
    if nm == "broken feed" and not broken_any:
        continue
    fig.add_scatter(x=o.cycle, y=o.ml_p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=o.cycle, y=o.ml_p10, fill="tonexty", fillcolor="rgba(11,143,214,0.12)" if nm == "clean" else "rgba(232,100,42,0.12)",
                    line=dict(width=0), name=f"ML 80% range ({nm})")
    fig.add_scatter(x=o.cycle, y=o.ml_p50, line=dict(color=colr, width=2, dash=dash), name=f"ML median ({nm})")
if truth is not None:
    cyc = o_clean.cycle.to_numpy()
    fig.add_scatter(x=cyc, y=np.minimum(truth + (cut - cyc), C.RUL_CAP), line=dict(color=GREY, dash="dot", width=1.2), name="true RUL (capped)")
for v, sev in ((C.SEV_CRITICAL, "CRITICAL"), (C.SEV_HIGH, "HIGH"), (C.SEV_MEDIUM, "MEDIUM")):
    fig.add_hline(y=v, line=dict(color=SEV_COL[sev], width=0.8, dash="dot"), annotation_text=sev, annotation_font_color=SEV_COL[sev], annotation_position="top left")
show(style(fig, 340, "RUL prediction, cycle by cycle", xaxis_title="cycle", yaxis_title="RUL (cycles)", yaxis_range=[0, 160]))

sens_show = st.selectbox("Sensor to inspect", bnd.cleaner.sensors, index=bnd.cleaner.sensors.index("s11") if "s11" in bnd.cleaner.sensors else 0,
                         format_func=lambda s: f"{s} · {C.SENSOR_NAMES[s]}")
fig = go.Figure()
fig.add_scatter(x=chaos_in.cycle, y=chaos_in[sens_show], mode="lines", line=dict(color="#C9D3DF", width=1), name="raw reading (what arrives)")
df_c, _ = bnd.cleaner.transform(chaos_in)
fig.add_scatter(x=df_c.cycle, y=df_c[f"z_{sens_show}"] * chaos_in[sens_show].std() + chaos_in[sens_show].mean(), line=dict(color=NAVY, width=1.8),
                name="after cleaning (rescaled for display)")
show(style(fig, 260, f"What the cleaning stage does to {C.SENSOR_NAMES[sens_show]}", xaxis_title="cycle"))

r = o_ch.iloc[-1]
if r.route != "MONITOR":
    dec = {k: r[k] for k in ("severity", "route", "rule", "corroborated", "evidence", "reasons")}
    wo = work_order(r, dec, drv_ch, sub, {"model": f"pramaan-{sub} v{bnd.version or 1}", "rules": C.RULES_VERSION, "data_sha256": "live-upload" if true_end is None else "nasa-test", "mlflow_run": "live"})
    with st.expander(f"Work order the agent produced · {wo['work_order_id']}", expanded=True):
        st.json(wo)
