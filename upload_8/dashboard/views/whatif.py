"""Agent what-if: change the agent's thresholds and see the trade-off between autonomy and risk."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, NAVY, ORANGE, TEAL, GREY, SEV_COL, SEVS, current_subset, kpis, load_fleet, load_hist, note, page_title, show, style,
                    triage_vec)

sub = current_subset()
_, met, _ = load_fleet(sub)
g = met["info"]["gate"]
page_title(f"Agent what-if · {sub}", "The agent is plain rules with thresholds. Move them and see, on held-out engines with known outcomes, "
                                      "how many decisions stay automatic, how many go to people, and how many mistakes slip through.")

v = load_hist(sub, "val").reset_index(drop=True)
truth = np.minimum(v.rul.to_numpy(float), C.RUL_CAP)
true_rul = v.rul.to_numpy(float)
E_all = (v.ml_p90 - v.ml_p10) / g["s_w"] + np.abs(np.minimum(v.phys_p50, C.RUL_CAP) - v.ml_p50) / g["s_g"]

with st.container(border=True):
    a, b, c, d = st.columns(4)
    crit = a.slider("CRITICAL if worst estimate ≤", 5, 30, C.SEV_CRITICAL, help="cycles")
    high = b.slider("HIGH if P10 ≤", crit + 5, 70, max(C.SEV_HIGH, crit + 5))
    med = c.slider("MEDIUM if P10 ≤", high + 5, 120, max(C.SEV_MEDIUM, high + 5))
    budget = d.slider("Human review budget", 0, 50, int(C.REVIEW_BUDGET * 100), 5, format="%d%%",
                      help="share of actionable cases the agent may hand to a planner; sets the evidence threshold")
    safety = st.toggle("Safety rule R1: CRITICAL is always raised automatically, even when the witnesses disagree", value=True)


def emax_for(bud, med_):
    worst = np.minimum(np.minimum(v.phys_p50, C.RUL_CAP), v.ml_p10)
    act = worst <= med_
    return float(np.quantile(E_all[act], 1 - bud / 100)) if bud > 0 and act.any() else float(E_all.max() + 1)


def evaluate(crit_, high_, med_, bud, safety_):
    e = emax_for(bud, med_) if bud != int(C.REVIEW_BUDGET * 100) or med_ != C.SEV_MEDIUM else g["e_max"]
    t = triage_vec(v, g["s_w"], g["s_g"], e, crit_, high_, med_, safety_auto=safety_)
    urgent = true_rul <= crit_
    acted = (t.severity == "CRITICAL") | (t.route == "PLANNER")
    act_zone = np.minimum(np.minimum(v.phys_p50, C.RUL_CAP), v.ml_p10) <= med_
    big = (t.route == "AUTO") & act_zone & (np.abs(v.ml_p50 - truth) > 25)
    return {
        "e_max": e, "t": t,
        "auto": float((t.route != "PLANNER").mean()),
        "human": float((t.route == "PLANNER").mean()),
        "missed": int((urgent & ~acted).sum()), "urgent": int(urgent.sum()),
        "early": int(((t.severity == "CRITICAL") & (true_rul > 40)).sum()),
        "big_auto": int(big.sum()), "auto_actionable": int(((t.route == "AUTO") & act_zone).sum()),
    }


res = evaluate(crit, high, med, budget, safety)
base = evaluate(C.SEV_CRITICAL, C.SEV_HIGH, C.SEV_MEDIUM, int(C.REVIEW_BUDGET * 100), True)


def delta(k, fmt="{:+d}"):
    dv = res[k] - base[k]
    return "same as shipped rules" if abs(dv) < 1e-9 else "vs shipped: " + (fmt.format(dv) if isinstance(dv, int) else f"{dv:+.0%}")


kpis([
    ("Handled automatically", f"{res['auto']:.0%}", delta("auto"), ""),
    ("Sent to people", f"{res['human']:.0%}", delta("human"), "warn"),
    ("Urgent cases missed", f"{res['missed']}", f"of {res['urgent']} urgent cycles · {delta('missed')}", "bad" if res["missed"] else "good"),
    ("Big errors acted on alone", f"{res['big_auto']}", f"error > 25 cycles, auto · {delta('big_auto')}", "bad" if res["big_auto"] > base["big_auto"] else ""),
    ("Too-early CRITICAL", f"{res['early']}", f"true RUL > 40 · {delta('early')}", ""),
])

c1, c2 = st.columns([1.3, 1])
with c1:
    xs, ys_big, ys_miss = [], [], []
    for bud in range(0, 55, 5):
        r = evaluate(crit, high, med, bud, safety)
        xs.append(r["human"]); ys_big.append(r["big_auto"]); ys_miss.append(r["missed"])
    fig = go.Figure()
    fig.add_scatter(x=xs, y=ys_big, mode="lines+markers", name="big errors acted on alone", line=dict(color=ORANGE, width=2.5),
                    text=[f"budget {b}%" for b in range(0, 55, 5)], hovertemplate="%{text}<br>%{x:.0%} to people · %{y} big auto errors<extra></extra>")
    fig.add_scatter(x=xs, y=ys_miss, mode="lines+markers", name="urgent cases missed", line=dict(color=SEV_COL["CRITICAL"], width=2, dash="dot"))
    fig.add_scatter(x=[res["human"]], y=[res["big_auto"]], mode="markers", marker=dict(size=16, color=NAVY, symbol="star"), name="your setting")
    show(style(fig, 340, "The trade-off: more human review → fewer risky automatic decisions", xaxis_title="share of decisions sent to people",
               yaxis_title="cycles (count)", xaxis_tickformat=".0%"))
with c2:
    t = res["t"]
    tab = pd.crosstab(pd.Categorical(t.severity, SEVS), pd.Categorical(t.route, ["AUTO", "PLANNER", "MONITOR"]), dropna=False)
    fig = go.Figure()
    for rr, col, lbl in (("AUTO", NAVY, "automatic"), ("PLANNER", ORANGE, "planner"), ("MONITOR", "#A9CDE8", "monitor")):
        fig.add_bar(y=SEVS, x=tab[rr].values, name=lbl, orientation="h", marker_color=col)
    show(style(fig, 340, "Decisions with your thresholds (all cycles)", barmode="stack", yaxis=dict(autorange="reversed")))

note(f"Evaluated on {v.unit.nunique()} held-out {sub} engines, every cycle of their life ({len(v):,} decisions). "
     f"Evidence threshold for this setting: {res['e_max']:.2f} (shipped: {g['e_max']:.2f}). Turning the safety rule off holds contested "
     "critical cases for review, which can delay urgent work orders.")
