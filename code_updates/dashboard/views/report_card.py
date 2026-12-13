"""Model report card: accuracy, honesty of the ranges, baselines, ablation and the witness study."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, EXT, OUT, NAVY, BLUE, ORANGE, TEAL, GREY, SEV_COL, SEVS, current_subset, kpis, load_fleet, load_json, note, page_title,
                    show, style, subsets)

page_title("Model report card", "Is the model accurate, are its ranges honest, and does each part of PRAMAAN earn its place? "
                                 "All numbers are on the official NASA test engines, which were never used for training.")
subs = subsets()
sub = st.segmented_control("Fleet", subs, default=current_subset(), key="rc_sub") or current_subset()
snap, met, _ = load_fleet(sub)
S = met["snapshot"]
y = np.minimum(snap.rul.to_numpy(float), C.RUL_CAP)
p = snap.ml_p50.to_numpy(float)

kpis([("RMSE", f"{S['rmse']:.2f}", f"cycles · {S['rmse_uncapped_truth']:.1f} vs uncapped truth", ""),
      ("MAE", f"{S['mae']:.1f}", "average miss, cycles", ""),
      ("NASA score", f"{S['nasa_score']:.0f}", "punishes late predictions harder", ""),
      ("80% range coverage", f"{S['coverage_80']:.0%}", f"below P10 {S['below_p10']:.0%} · above P90 {S['above_p90']:.0%}", ""),
      ("Urgent caught", f"{S['true_critical'] - S['missed_urgent']}/{S['true_critical']}", "true RUL ≤ 15", "good")])

t1, t2, t3, t4 = st.tabs(["🎯 Accuracy", "📏 Honest ranges", "🏁 Baselines & ablation", "⚖️ Does physics help?"])
with t1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = go.Figure()
        for sev in SEVS:
            d = snap[snap.severity == sev]
            fig.add_scatter(x=np.minimum(d.rul, C.RUL_CAP), y=d.ml_p50, mode="markers", name=sev.title(), marker=dict(color=SEV_COL[sev], size=8, opacity=.85),
                            error_y=dict(type="data", symmetric=False, array=d.ml_p90 - d.ml_p50, arrayminus=d.ml_p50 - d.ml_p10, color="rgba(120,130,150,.35)", thickness=1),
                            text=[f"engine {u}" for u in d.unit], hovertemplate="%{text}<br>true %{x:.0f} · predicted %{y:.0f}<extra></extra>")
        fig.add_shape(type="line", x0=0, y0=0, x1=C.RUL_CAP, y1=C.RUL_CAP, line=dict(color=GREY, dash="dot"))
        show(style(fig, 380, "Predicted vs true remaining life (bars = 80% range)", xaxis_title="true RUL (capped at 125)", yaxis_title="predicted RUL"))
    with c2:
        bins = [0, 15, 40, 80, 125.1]
        lbl = ["0–15 (critical)", "15–40", "40–80", "80–125"]
        z = pd.cut(y, bins, labels=lbl, include_lowest=True)
        err = pd.DataFrame({"zone": z, "abs": np.abs(p - y), "signed": p - y})
        g = err.groupby("zone", observed=False).agg(mae=("abs", "mean"), bias=("signed", "mean"), n=("abs", "size")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=g.zone, y=g.mae, marker_color=[SEV_COL["CRITICAL"], SEV_COL["HIGH"], SEV_COL["MEDIUM"], SEV_COL["LOW"]],
                    text=[f"{m:.1f}<br>n={n}" for m, n in zip(g.mae, g.n)], textposition="outside", name="MAE")
        show(style(fig, 380, "Average miss by how close the engine is to failure", legend_bottom=False, xaxis_title="true RUL zone (cycles)",
                   yaxis_title="MAE (cycles)", yaxis_range=[0, g.mae.max() * 1.35]))
    note("The model is most accurate where it matters: near failure. Far from failure every engine looks healthy, so the exact number matters less.")
    cm = pd.read_csv(OUT / sub / "severity_confusion.csv", index_col=0)
    fig = go.Figure(go.Heatmap(z=cm.values, x=[f"agent: {c}" for c in cm.columns], y=[f"true: {i}" for i in cm.index], colorscale="Blues",
                               text=cm.values, texttemplate="%{text}", showscale=False))
    show(style(fig, 280, "Severity: what the agent said vs what was true", legend_bottom=False, yaxis=dict(autorange="reversed")))
    note("Mistakes sit one step off the diagonal and lean towards caution (agent says more urgent than true), which is the safe direction.")

with t2:
    zc = pd.cut(y, [0, 40, 80, 125.1], labels=["≤ 40", "40–80", "> 80"], include_lowest=True)
    inside = (snap.rul.clip(upper=C.RUL_CAP) >= snap.ml_p10) & (snap.rul.clip(upper=C.RUL_CAP) <= snap.ml_p90)
    below = snap.rul.clip(upper=C.RUL_CAP) < snap.ml_p10
    cov = pd.DataFrame({"zone": zc, "in": inside, "below": below}).groupby("zone", observed=False).mean().reset_index()
    allc = []
    for s in subs:
        m = load_fleet(s)[1]
        allc.append({"subset": s, "test": m["snapshot"]["coverage_80"], "held-out replay": m["lifetime"]["rows_coverage_80"], "fit (out-of-fold)": m["info"]["oof_coverage"]})
    A = pd.DataFrame(allc)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for col, nm, colr in (("fit (out-of-fold)", "calibration (out-of-fold)", GREY), ("held-out replay", "held-out engines, every cycle", TEAL), ("test", "NASA test, last cycle", NAVY)):
            fig.add_bar(x=A.subset, y=A[col], name=nm, marker_color=colr, text=[f"{v:.0%}" for v in A[col]], textposition="outside")
        fig.add_hline(y=0.8, line=dict(color=ORANGE, dash="dash"), annotation_text="promised 80%", annotation_position="top left")
        show(style(fig, 340, "How often the truth falls inside the 80% range", barmode="group", yaxis_tickformat=".0%", yaxis_range=[0, 1.05]))
    with c2:
        fig = go.Figure()
        fig.add_bar(x=cov.zone.astype(str), y=cov["in"], name="inside range", marker_color=NAVY, text=[f"{v:.0%}" for v in cov["in"]], textposition="outside")
        fig.add_bar(x=cov.zone.astype(str), y=cov["below"], name="truth below P10 (risky side)", marker_color=SEV_COL["CRITICAL"],
                    text=[f"{v:.0%}" for v in cov["below"]], textposition="outside")
        show(style(fig, 340, f"{sub}: coverage by zone (calibrated separately per zone)", barmode="group", yaxis_tickformat=".0%", yaxis_range=[0, 1.05],
                   xaxis_title="predicted RUL zone"))
    note("The ranges come from conformalized quantile regression: each risk zone gets its own correction, learned on out-of-fold predictions and applied to the final model. "
         "On the NASA test engines coverage is 73–78%, a little under the promised 80% on the last-cycle snapshot; on held-out engines over their "
         "whole life it is 78–83%. We report this gap rather than hide it.")

with t3:
    base = load_json(EXT / "baselines.json")
    if base:
        B = pd.DataFrame(base[sub])
        B = B[B.model != "PRAMAAN physics witness"].copy()
        order = ["Fleet average (no model)", "Linear regression", "Random forest", "Our model WITHOUT our data cleaning", "PRAMAAN data witness (P50)"]
        B["o"] = B.model.map({m: i for i, m in enumerate(order)})
        B = B.sort_values("o")
        colors = [GREY, "#9AA9BC", "#6E85A3", ORANGE, NAVY]
        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig = go.Figure(go.Bar(y=B.model, x=B.rmse, orientation="h", marker_color=colors, text=[f"{v:.1f}" for v in B.rmse], textposition="outside"))
            show(style(fig, 330, f"{sub}: error of each approach (RMSE, lower is better)", legend_bottom=False, yaxis=dict(autorange="reversed"),
                       xaxis_range=[0, B.rmse.max() * 1.15]))
        with c2:
            lit = pd.DataFrame({"Published model": ["LSTM (2017)", "DCNN (2018)", "MS-DCNN (2020)", "PRAMAAN (ours)"],
                                "FD001": [16.1, 12.6, 11.4, None], "FD002": [24.5, 22.4, 19.4, None], "FD003": [16.2, 12.6, 11.7, None], "FD004": [28.2, 23.3, 22.2, None]})
            summ = pd.read_csv(OUT / "summary.csv").set_index("subset")
            for s in subs:
                lit.loc[3, s] = round(float(summ.loc[s, "rmse"]), 1)
            st.markdown("**Published results (RMSE)**")
            st.dataframe(lit, hide_index=True, width="stretch")
            st.caption("Values compiled in arXiv:2202.10916, Table 4. Papers differ on caps and test truth, so this is a sanity check, not a leaderboard. "
                       "On FD002/FD004 our error against uncapped truth is higher (22.7 / 24.0) because some engines there have far more than 125 cycles left.")
        st.markdown("**What this shows**")
        rf = B[B.model == "Random forest"].rmse.iloc[0]
        ab = B[B.model == "Our model WITHOUT our data cleaning"].rmse.iloc[0]
        ours = B[B.model == "PRAMAAN data witness (P50)"].rmse.iloc[0]
        gain = {k: 1 - [b for b in base[k] if b["model"] == "PRAMAAN data witness (P50)"][0]["rmse"] /
                [b for b in base[k] if b["model"] == "Our model WITHOUT our data cleaning"][0]["rmse"] for k in base}
        st.markdown(f"- **Our cleaning is what makes the hard fleets work:** without it the same model's error is "
                    f"{1 / (1 - gain['FD002']):.1f}× higher on FD002 and {1 / (1 - gain['FD004']):.1f}× higher on FD004 (six flight conditions). "
                    f"On {sub}: {ab:.1f} → {ours:.1f}. On single-condition fleets (FD001) the gain is small, as expected.\n"
                    f"- **A random forest on our features gets close ({rf:.1f})**, but gives one number with no honest range, so the agent could not "
                    "tell when to trust it. The range is what makes automatic decisions safe.\n"
                    "- Each simple baseline is trained and tested on exactly the same engines and features. Run `python extras.py` to reproduce.")

with t4:
    ws = load_json(OUT / "witness_study.json")
    if ws:
        rows = []
        for cond, v in ws["conditions"].items():
            for gk, lab in (("ml_band_only", "ML range only"), ("evidence_score", "ML range + physics (PRAMAAN)")):
                gg = v["gates"][gk]
                rows.append({"condition": cond.split(" (")[0], "gate": lab, "big errors at 50% autonomy": gg["large_err_rate_keep50"],
                             "big errors caught by 30% review": gg["large_errors_flagged_at_30pct_review"], "AURC": gg["aurc"]})
        W = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        for col, m, title, fmt in ((c1, "big errors at 50% autonomy", "Big errors the agent acts on alone (lower is better)", ".1%"),
                                   (c2, "big errors caught by 30% review", "Big errors caught when 30% go to people (higher is better)", ".0%")):
            fig = go.Figure()
            for lab, colr in (("ML range only", "#9AA9BC"), ("ML range + physics (PRAMAAN)", NAVY)):
                d = W[W.gate == lab]
                fig.add_bar(x=d.condition, y=d[m], name=lab, marker_color=colr, text=[format(v, fmt) for v in d[m]], textposition="outside")
            with col:
                show(style(fig, 330, title, barmode="group", yaxis_tickformat=fmt.replace("1", "0") if "%" in fmt else None,
                           yaxis_range=[0, W[m].max() * 1.3]))
        note("Honest finding: in normal conditions the ML's own range is already a good warning sign, so physics adds little. "
             "When something new happens (a fault the ML never saw, or a slowly drifting sensor) the ML stays confident while wrong, "
             "and the physics disagreement is what catches it. That is why the agent uses both.")
