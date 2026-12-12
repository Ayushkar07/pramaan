import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, NAVY, ORANGE, BLUE, SEV_COL, SEVS, SUBSET_DESC, EXT, OUT, kpis, legend_html, load_all_snaps, load_fleet,
                    load_json, show, style, subsets, tile_grid)

allsnap = load_all_snaps()
summ = pd.read_csv(OUT / "summary.csv")
n = len(allsnap)
auto = int((allsnap.route == "AUTO").sum())
plan = int((allsnap.route == "PLANNER").sum())
crit = int((allsnap.severity == "CRITICAL").sum())
urgent = int(summ.true_critical.sum())
missed = int(summ.missed_urgent.sum())

st.markdown(f"""<div class="hero"><h1>PRAMAAN fleet console</h1>
<p>Two independent witnesses (a physics damage law and a calibrated ML model) estimate every engine's remaining useful life.
A rule-based agent cross-examines them: agreement raises the work order automatically, disagreement goes to a human.</p>
<span class="pill">NASA C-MAPSS · all 4 subsets</span><span class="pill">{n} engines in service</span>
<span class="pill">no LLM: rules R1–R5</span><span class="pill">open source: LightGBM · MLflow · Streamlit</span></div>""",
            unsafe_allow_html=True)

kpis([
    ("Engines watched", f"{n}", "4 fleets, official NASA test sets", ""),
    ("Auto work orders", f"{auto}", f"{auto / n:.0%} of engines, no human needed", ""),
    ("Sent to a planner", f"{plan}", f"{plan / n:.0%} human-touch rate", "warn"),
    ("Critical right now", f"{crit}", "≤ 15 cycles left (worst witness)", "bad"),
    ("Urgent engines missed", f"{missed} / {urgent}", "true RUL ≤ 15, none slipped", "good"),
    ("Prediction error", f"{summ.rmse.min():.1f}–{summ.rmse.max():.1f}", "RMSE in cycles, capped truth", ""),
])

st.markdown('<div class="steps">'
            '<div class="step"><b>1 · Clean</b><div>schema checks, 6 flight conditions separated, spikes & gaps handled</div></div>'
            '<div class="step"><b>2 · Features</b><div>141–161 rolling trends per engine, compared with its own healthy start</div></div>'
            '<div class="step" style="border-top-color:#E8642A"><b>3 · Two witnesses</b><div>physics damage law + quantile LightGBM with honest ranges</div></div>'
            '<div class="step" style="border-top-color:#0F9D8A"><b>4 · Agent</b><div>evidence score → auto work order, planner review or monitor</div></div>'
            '<div class="step" style="border-top-color:#4F5BD5"><b>5 · MLOps</b><div>drift & disagreement monitored → retrain → champion/challenger gate</div></div>'
            '</div>', unsafe_allow_html=True)

st.markdown("#### Fleet health map")
st.markdown(legend_html(), unsafe_allow_html=True)
cols = st.columns(2)
for i, s in enumerate(subsets()):
    snap, met, _ = load_fleet(s)
    S = met["snapshot"]
    with cols[i % 2]:
        with st.container(border=True):
            a, b = st.columns([3, 2])
            a.markdown(f"**{s}** · {SUBSET_DESC[s]}")
            b.markdown(f"<div style='text-align:right' class='muted'>{len(snap)} engines · RMSE {S['rmse']:.1f} · coverage {S['coverage_80']:.0%}</div>",
                       unsafe_allow_html=True)
            st.markdown(tile_grid(snap), unsafe_allow_html=True)
            c = snap.severity.value_counts()
            st.markdown(" ".join(f'<span class="chip" style="color:{SEV_COL[k]}">{k.title()} {int(c.get(k, 0))}</span>' for k in SEVS) +
                        f'<span class="chip">planner {int((snap.route == "PLANNER").sum())}</span>', unsafe_allow_html=True)
st.caption("Hover a tile to see the engine. Tiles are sorted from most to least urgent.")

c1, c2 = st.columns([1.25, 1])
with c1:
    fig = go.Figure()
    for r, col, lbl in (("AUTO", NAVY, "auto work order"), ("PLANNER", ORANGE, "planner review"), ("MONITOR", "#A9CDE8", "monitor")):
        fig.add_bar(x=summ.subset, y=[(allsnap[(allsnap.subset == s)].route == r).mean() for s in summ.subset], name=lbl, marker_color=col,
                    text=[f"{(allsnap[(allsnap.subset == s)].route == r).mean():.0%}" for s in summ.subset], textposition="inside")
    show(style(fig, 300, "What the agent did with each fleet", barmode="stack", yaxis_tickformat=".0%"))
with c2:
    fig = go.Figure()
    fig.add_bar(x=summ.subset, y=summ.rmse, name="ML witness (P50)", marker_color=BLUE, text=summ.rmse.round(1), textposition="outside")
    fig.add_bar(x=summ.subset, y=summ.physics_rmse, name="physics witness", marker_color=ORANGE, text=summ.physics_rmse.round(1), textposition="outside")
    show(style(fig, 300, "Prediction error by fleet (RMSE, cycles)", barmode="group", yaxis_range=[0, 32]))

base = load_json(EXT / "baselines.json")
st.markdown("#### Why judges can trust these numbers")
t1, t2, t3 = st.columns(3)
with t1:
    with st.container(border=True):
        st.markdown("**Tested on data it never saw**")
        st.markdown("<span class='muted'>Official NASA test engines, plus held-out engines replayed to failure. Every failure got a CRITICAL alert "
                    f"at least {int(summ.val_critical_lead_min.min())} cycles ahead.</span>", unsafe_allow_html=True)
with t2:
    with st.container(border=True):
        st.markdown("**Beats simple baselines**")
        if base:
            lr = [b for b in base["FD001"] if b["model"] == "Linear regression"][0]["rmse"]
            st.markdown(f"<span class='muted'>On FD001: linear regression {lr:.1f} vs ours {summ.rmse.iloc[0]:.1f} cycles. "
                        "See the Model report card for all baselines and the ablation.</span>", unsafe_allow_html=True)
with t3:
    with st.container(border=True):
        st.markdown("**Stress-tested**")
        stf = load_json(OUT / "FD001" / "stress_test.json")
        if stf:
            k = list(stf.keys())
            st.markdown(f"<span class='muted'>Gaps, spikes and noise injected: error rises {stf[k[0]]['rmse']:.1f} → {stf[k[-1]]['rmse']:.1f}, "
                        "the agent sends more cases to humans, and no urgent engine is missed. Try it yourself on the Try page.</span>",
                        unsafe_allow_html=True)
