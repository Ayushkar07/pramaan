import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (C, NAVY, BLUE, ORANGE, GREY, SEV_COL, ROUTE_LBL, current_subset, load_bundle, load_fleet, load_hist,
                    page_title, show, style, tag, kpis)

sub = current_subset()
snap, met, wos = load_fleet(sub)
hist = load_hist(sub)
I = met["info"]
gate = I["gate"]

page_title(f"Engine deep-dive · {sub}", "Both witnesses over the engine's life, the rule the agent applied, and the work order it produced.")
a, b = st.columns([2, 1])
default = int(snap.sort_values("ml_p10").iloc[0].unit)
units = sorted(snap.unit.tolist())
sev_of = snap.set_index("unit").severity
u = a.selectbox("Engine", units, index=units.index(st.session_state.get("eng_pick", default)) if st.session_state.get("eng_pick") in units else units.index(default),
                format_func=lambda x: f"engine {x} · {sev_of.loc[x]}")
show_truth = b.toggle("Show benchmark true RUL", value=True, help="Known only because this is a benchmark; the agent never sees it.")
h = hist[hist.unit == u].sort_values("cycle")
r = snap[snap.unit == u].iloc[0]

kpis([
    ("Decision", r.severity, ROUTE_LBL[r.route], "bad" if r.severity == "CRITICAL" else "warn" if r.severity == "HIGH" else ""),
    ("ML witness", f"{r.ml_p50:.0f} cyc", f"80% range {r.ml_p10:.0f}–{r.ml_p90:.0f}", ""),
    ("Physics witness", f"{min(r.phys_p50, 999):.0f} cyc", f"P10–P90 {r.phys_p10:.0f}–{min(r.phys_p90, 999):.0f}" if np.isfinite(r.phys_p10) else str(r.phys_status), ""),
    ("Evidence score", f"{r.evidence:.2f}", f"threshold {gate['e_max']:.2f} · {'agree' if r.corroborated else 'DISAGREE'}", "" if r.corroborated else "warn"),
    ("Data quality", f"{r.dq_recent:.0%}", "recent cycles usable", "good" if r.dq_recent >= C.DQ_MIN else "bad"),
] + ([("True RUL", f"{int(r.rul)} cyc", "benchmark only", "")] if show_truth else []))

c1, c2 = st.columns([2, 1])
with c1:
    fig = go.Figure()
    fig.add_scatter(x=h.cycle, y=h.ml_p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=h.cycle, y=h.ml_p10, fill="tonexty", fillcolor="rgba(11,143,214,0.18)", line=dict(width=0), name="ML 80% range (P10–P90)")
    fig.add_scatter(x=h.cycle, y=h.ml_p50, line=dict(color=BLUE, width=2.2), name="ML median")
    deg = h[h.phys_status == "degrading"]
    fig.add_scatter(x=deg.cycle, y=np.minimum(deg.phys_p50, 200), line=dict(color=ORANGE, width=2, dash="dash"), name="physics median")
    if show_truth:
        fig.add_scatter(x=h.cycle, y=np.minimum(h.rul, C.RUL_CAP), line=dict(color=GREY, width=1.2, dash="dot"), name="true RUL (capped)")
    for v, sev in ((C.SEV_CRITICAL, "CRITICAL"), (C.SEV_HIGH, "HIGH"), (C.SEV_MEDIUM, "MEDIUM")):
        fig.add_hline(y=v, line=dict(color=SEV_COL[sev], width=0.8, dash="dot"), annotation_text=sev, annotation_font_color=SEV_COL[sev],
                      annotation_position="top left")
    on = h.onset_cycle.dropna()
    if len(on):
        fig.add_vline(x=on.iloc[-1], line=dict(color=ORANGE, width=1, dash="dot"), annotation_text="wear starts", annotation_position="bottom right")
    contested = h[~h.corroborated.astype(bool)]
    if len(contested):
        fig.add_scatter(x=contested.cycle, y=np.full(len(contested), 152), mode="markers", marker=dict(symbol="x", color="#E8642A", size=6),
                        name="witnesses disagree")
    show(style(fig, 360, "Remaining useful life: two witnesses", xaxis_title="cycle", yaxis_title="RUL (cycles)", yaxis_range=[0, 160]))

    bnd = load_bundle(sub)
    fig = go.Figure()
    fig.add_scatter(x=h.cycle, y=h.D, line=dict(color=NAVY, width=1.6), name="damage D = 1 − health index (T30, T50, Ps30, phi)")
    if bnd is not None:
        if np.isfinite(r.get("phys_a", np.nan)) and len(on):
            xs = np.arange(h.cycle.max(), h.cycle.max() + max(5, int(min(r.phys_p50, 150))) + 1)
            fig.add_scatter(x=xs, y=bnd.physics.curve(r.phys_a, r.phys_b, on.iloc[-1], xs), line=dict(color=ORANGE, dash="dash", width=2.2),
                            name="damage law extrapolated: dD/dt = βD")
        fig.add_hline(y=bnd.physics.D_f, line=dict(color="#C62828", dash="dash", width=1), annotation_text="failure threshold")
    show(style(fig, 280, "Physics witness: how close is the compressor to its failure threshold?", xaxis_title="cycle", yaxis_title="damage D"))

with c2:
    st.markdown("**How the agent decided**")
    fired = r.rule
    worst = min(min(r.phys_p50, C.RUL_CAP), r.ml_p10)
    checks = [
        ("R1", f"Worst witness ≤ {C.SEV_CRITICAL} cycles?", f"worst = {worst:.0f}", "CRITICAL work order, always automatic (safety)"),
        ("R2", "Witnesses disagree, bad data or unseen flight condition?",
         f"evidence {r.evidence:.2f} vs {gate['e_max']:.2f} · data {r.dq_recent:.0%} · condition {'seen' if r.regime_ok else 'NEW'}", "send to a human planner"),
        ("R3", f"ML P10 ≤ {C.SEV_HIGH} cycles?", f"P10 = {r.ml_p10:.0f}", "HIGH work order"),
        ("R4", f"Wear started or ML P10 ≤ {C.SEV_MEDIUM}?", f"onset {'yes' if r.onset_flag else 'no'} · P10 = {r.ml_p10:.0f}", "MEDIUM inspection order"),
        ("R5", "Otherwise", "", "keep monitoring"),
    ]
    order = [c[0] for c in checks]
    html = ""
    for rid, q, val, act in checks:
        cls = "rule on" if rid == fired else ("rule skip" if order.index(rid) > order.index(fired) else "rule")
        res = f"<b style='color:{NAVY}'>YES → {act}</b>" if rid == fired else ("no" if order.index(rid) < order.index(fired) else "not checked")
        html += f'<div class="{cls}"><b>{rid}</b> · {q}<br><span class="muted">{val}</span> &nbsp; {res}</div>'
    st.markdown(html, unsafe_allow_html=True)
    if isinstance(r.reasons, str) and r.reasons:
        st.warning(r.reasons)
    wo = next((w for w in wos.values() if w["engine"] == u), None)
    if wo:
        with st.container(border=True):
            st.markdown(f"{tag(wo['severity'])} &nbsp; **{wo['work_order_id']}** · {wo['status'].replace('_', ' ').lower()}", unsafe_allow_html=True)
            st.markdown(f"Due in **≤ {wo['due_in_cycles']} cycles** · RUL range {wo['rul_band_cycles']['p10']:.0f}–{wo['rul_band_cycles']['p90']:.0f} · "
                        f"physics {wo['physics_rul_cycles']['p50']:.0f}")
            st.markdown(f"**Task:** {wo['suggested_task']}")
            st.markdown("**Why:** " + ", ".join(f"{d['name']} ({d['effect_on_rul']:+.0f} cycles)" for d in wo["top_drivers"]))
            st.caption(f"Trace: {wo['trace']['model']} · rules v{wo['trace']['rules']} · data {wo['trace']['data_sha256']} · MLflow run {wo['trace']['mlflow_run']}")
            st.download_button("Download work order (JSON)", json.dumps(wo, indent=2), file_name=f"{wo['work_order_id']}.json", mime="application/json",
                               width="stretch")
        with st.expander("Work order JSON"):
            st.json(wo)
    else:
        st.info("No work order: the engine is healthy and is being monitored.")
