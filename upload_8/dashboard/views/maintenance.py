"""Maintenance & value: spare-parts forecast, hangar schedule, and three maintenance strategies compared."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, EXT, NAVY, BLUE, ORANGE, TEAL, INDIGO, GREY, SEV_COL, current_subset, kpis, load_fleet, load_hist, load_json,
                    note, page_title, show, style, subsets, task_type)

sub = current_subset()
snap, met, _ = load_fleet(sub)
page_title(f"Maintenance & value · {sub}", "From predictions to a plan: which parts to stock, when each engine goes into the hangar, "
                                           "and what predictive maintenance saves compared with the usual approaches.")

tab1, tab2, tab3 = st.tabs(["💰 Strategy comparison", "🗓️ Hangar schedule", "📦 Spare-parts forecast"])

# ------------------------------------------------------------------ strategy comparison
with tab3:
    st.markdown("**How many engines will need a shop visit, and which kit?** Each engine's prediction is a range, so the forecast "
                "adds up probabilities instead of counting single guesses.")
    p = snap[["ml_p10", "ml_p50", "ml_p90"]].to_numpy(float)
    kind = snap.drivers.map(task_type).to_numpy()
    H = np.arange(0, 101, 5)

    def cdf(h):
        """P(RUL <= h) per engine, linear between P10/P50/P90 and extended at the ends."""
        out = np.empty(len(p))
        for i, (a, b, c) in enumerate(p):
            xs, ys = [a - (b - a) * 0.8, a, b, c, c + (c - b) * 0.8], [0, 0.1, 0.5, 0.9, 1.0]
            out[i] = np.interp(h, xs, ys, left=0, right=1)
        return out

    hpc = np.array([cdf(h)[kind == "HPC"].sum() for h in H])
    fan = np.array([cdf(h)[kind == "FAN"].sum() for h in H])
    kpis([(f"Next {h} cycles", f"{hpc[H == h][0] + fan[H == h][0]:.1f}", f"compressor kits {hpc[H == h][0]:.1f} · fan kits {fan[H == h][0]:.1f}", "")
          for h in (15, 40, 80)])
    fig = go.Figure()
    fig.add_scatter(x=H, y=hpc, stackgroup="k", name="compressor (HPC) kits", line=dict(color=NAVY, width=0.5), fillcolor="rgba(10,47,92,.75)")
    fig.add_scatter(x=H, y=fan, stackgroup="k", name="fan kits", line=dict(color=TEAL, width=0.5), fillcolor="rgba(15,157,138,.7)")
    show(style(fig, 320, "Expected shop visits within the next N cycles", xaxis_title="planning horizon (cycles)", yaxis_title="engines (expected)"))
    note("Kit type comes from the work order's top drivers: fan-speed and bypass sensors point to the fan, compressor temperatures and pressures to the HPC.")

# ------------------------------------------------------------------ hangar schedule
with tab2:
    orders = snap[snap.route.isin(["AUTO", "PLANNER"]) & snap.severity.isin(["CRITICAL", "HIGH", "MEDIUM"])].copy()
    orders["worst"] = np.floor(np.minimum(orders.ml_p10, np.minimum(orders.phys_p50, C.RUL_CAP))).astype(int)
    orders["due"] = np.maximum(0, orders.worst - C.LEAD_CYCLES)
    orders["kit"] = orders.drivers.map(task_type)
    a, b, c = st.columns(3)
    bays = a.slider("Engine-change bays", 1, 8, 4)
    dur = b.slider("Bay time per engine change (cycles)", 1, 10, 3, help="1 cycle ≈ 1 flight; the engine is swapped for a spare and repaired off the aircraft")
    incl = c.toggle("Include planner cases", value=True, help="Cases still waiting for a human decision are booked tentatively.")
    med = c.toggle("Also book MEDIUM orders", value=False, help="MEDIUM orders are on-wing inspections and normally do not need a bay")
    if not incl:
        orders = orders[orders.route != "PLANNER"]
    if not med:
        orders = orders[orders.severity != "MEDIUM"]
    pri = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    orders = orders.assign(p=orders.severity.map(pri)).sort_values(["due", "p"])
    free = np.zeros(bays)
    rows = []
    for r in orders.itertuples():
        k = int(np.argmin(free))
        start = free[k]
        free[k] = start + dur
        rows.append({"engine": int(r.unit), "severity": r.severity, "bay": f"bay {k + 1}", "start": start, "end": start + dur, "due": r.due,
                     "late": start > r.worst, "buffer": r.due < start <= r.worst, "worst": r.worst, "kit": r.kit, "tentative": r.route == "PLANNER"})
    sch = pd.DataFrame(rows)
    if len(sch):
        horizon = float(max(sch.end.max(), 1))
        kpis([("Shop visits booked", f"{len(sch)}", f"{int(sch.tentative.sum())} tentative (planner)", ""),
              ("Booked in time", f"{(~sch.late).mean():.0%}", f"before the cautious failure estimate · {int(sch.buffer.sum())} use the 5-cycle buffer", "good" if not sch.late.any() else "warn"),
              ("At risk", f"{int(sch.late.sum())}", "would fly past the estimate: add a bay or ground the engine", "bad" if sch.late.any() else "good"),
              ("Hangar busy until", f"cycle {sch.end.max():.0f}", f"{bays} bays × {dur} cycles per visit", "")])
        fig = go.Figure()
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            d = sch[sch.severity == sev]
            if len(d):
                fig.add_bar(y=d.bay, x=d.end - d.start, base=d.start, orientation="h", name=sev.title(), marker_color=SEV_COL[sev],
                            marker_line=dict(color=["#111" if l else "white" for l in d.late], width=[2.5 if l else 1 for l in d.late]),
                            text=[f"{e}" for e in d.engine], textposition="inside", insidetextanchor="middle",
                            hovertemplate=[f"engine {e} · {k} kit · bay cycles {s:.0f}–{en:.0f} · due {du} · cautious failure estimate {w}{' · AT RISK' if l else ''}<extra></extra>"
                                           for e, k, s, en, du, w, l in zip(d.engine, d.kit, d.start, d.end, d.due, d.worst, d.late)])
        show(style(fig, 120 + 46 * bays, "Engine-change plan (number = engine, black outline = at risk)", barmode="overlay",
                   xaxis_title="cycles from now", yaxis=dict(autorange="reversed")))
        note("Earliest-due-first booking: the most urgent work order takes the first free bay. Add bays or shorten visits to clear late bookings.")
        with st.expander("Booking list"):
            st.dataframe(sch.drop(columns=["late", "buffer"]).assign(status=np.where(sch.late, "AT RISK", "in time")).round(0), hide_index=True, width="stretch")
    else:
        st.info("No work orders to schedule.")

# ------------------------------------------------------------------ strategy comparison
with tab1:
    st.markdown("**Three ways to maintain the same engines.** Replayed on held-out engines that ran to failure (never used for training).")
    scope = st.radio("Engines", ["Selected fleet", "All four fleets"], horizontal=True, key="strat_scope")
    subs = [sub] if scope == "Selected fleet" else subsets()
    with st.expander("Cost assumptions (change them)", expanded=False):
        q1, q2, q3, q4 = st.columns(4)
        c_plan = q1.number_input("Planned shop visit (cost units)", 0.1, 100.0, 1.0, 0.1)
        ratio = q2.slider("Unplanned failure costs ×", 2, 30, C.COST_RATIO, help="engine removal on the wing, flight disruption, secondary damage")
        d_plan = q3.number_input("Planned visit downtime (days)", 1, 120, 10)
        d_fail = q4.number_input("Unplanned failure downtime (days)", 1, 365, 35)
        st.caption("These are assumptions for illustration, not airline data. Wasted life is charged at the planned-visit cost spread over a typical life.")
    dq = load_json(EXT / "data_quality.json") or {}
    rows = []
    for s in subs:
        v = load_hist(s, "val").sort_values(["unit", "cycle"])
        T = dq.get(s, {}).get("lifetime_cycles", {}).get("p10", 150)
        typical = dq.get(s, {}).get("lifetime_cycles", {}).get("median", 200)
        for u, h in v.groupby("unit"):
            L = int(h.cycle.max())
            crit = h[(h.severity == "CRITICAL") & (h.route == "AUTO")]
            if len(crit):
                r = crit.iloc[0]
                due = max(0, int(np.floor(min(r.ml_p10, min(r.phys_p50, C.RUL_CAP)) - C.LEAD_CYCLES)))
                pull = min(int(r.cycle) + due, L)
            else:
                pull = None
            rows.append({"subset": s, "unit": u, "life": L, "T": T, "typical": typical, "pull": pull})
    E = pd.DataFrame(rows)
    T_user = st.slider("Fixed-interval strategy: service every … cycles", 80, 300, int(E["T"].median()),
                       help="Default = the age by which 10% of training engines had already failed.")

    def strat(name):
        fails = used = cost = down = 0.0
        for e in E.itertuples():
            unit_val = c_plan / e.typical
            if name == "run":
                fails += 1; used += 1; cost += c_plan * ratio; down += d_fail
            elif name == "fixed":
                if e.life <= T_user:
                    fails += 1; used += 1; cost += c_plan * ratio; down += d_fail
                else:
                    used += T_user / e.life; cost += c_plan + (e.life - T_user) * unit_val; down += d_plan
            else:
                if e.pull is None or e.pull >= e.life:
                    fails += 1; used += 1; cost += c_plan * ratio; down += d_fail
                else:
                    used += e.pull / e.life; cost += c_plan + (e.life - e.pull) * unit_val; down += d_plan
        n = len(E)
        return {"failures": int(fails), "life_used": used / n, "cost": cost, "downtime": down}

    res = {"Run to failure": strat("run"), f"Fixed interval ({T_user} cycles)": strat("fixed"), "PRAMAAN predictive": strat("pramaan")}
    R = pd.DataFrame(res).T
    best = R.cost.idxmin()
    save_fixed = 1 - R.cost.iloc[2] / R.cost.iloc[1]
    kpis([("Engines replayed", f"{len(E)}", "held-out, ran to failure", ""),
          ("PRAMAAN in-service failures", f"{int(R.failures.iloc[2])}", f"fixed interval: {int(R.failures.iloc[1])}", "good" if R.failures.iloc[2] == 0 else "bad"),
          ("Engine life used", f"{R.life_used.iloc[2]:.0%}", f"fixed interval: {R.life_used.iloc[1]:.0%}", ""),
          ("Cost vs fixed interval", f"{save_fixed:+.0%}".replace("+", "−") if save_fixed > 0 else f"+{-save_fixed:.0%}",
           "lower is better", "good" if save_fixed > 0 else "warn"),
          ("Downtime vs run-to-failure", f"−{1 - R.downtime.iloc[2] / R.downtime.iloc[0]:.0%}", "days out of service", "good")])
    cols = [GREY, BLUE, TEAL]
    g1, g2, g3 = st.columns(3)
    for col, metric, title, fmt in ((g1, "cost", "Total cost (units)", ".0f"), (g2, "failures", "Engines that failed in service", ".0f"),
                                    (g3, "life_used", "Share of engine life used", ".0%")):
        fig = go.Figure(go.Bar(x=R.index.str.replace(" (", "<br>(", regex=False), y=R[metric], marker_color=cols,
                               text=[format(v, fmt) for v in R[metric]], textposition="outside"))
        with col:
            show(style(fig, 300, title, legend_bottom=False, yaxis_tickformat=".0%" if metric == "life_used" else None,
                       yaxis_range=[0, R[metric].max() * 1.2 + (0.01 if metric != "failures" else 1)]))
    note("Run to failure wastes no life but every engine breaks in service. Fixed intervals avoid most failures but throw away "
         "good life and still miss the early failures. PRAMAAN pulls each engine shortly before its own failure.")
    S = met["snapshot"]
    with st.container(border=True):
        st.markdown("**Why the agent plans on the cautious estimate (P10)**")
        fig = go.Figure(go.Bar(x=["plan at P10 (cautious)", "plan at P50 (median)", "plan at P90 (optimistic)"],
                               y=[S["cost_plan_at_p10"], S["cost_plan_at_p50"], S["cost_plan_at_p90"]], marker_color=[TEAL, BLUE, ORANGE],
                               text=[f"{v:.0f}" for v in (S["cost_plan_at_p10"], S["cost_plan_at_p50"], S["cost_plan_at_p90"])], textposition="outside"))
        show(style(fig, 260, None, legend_bottom=False, yaxis_title="decision cost (9:1 late vs early)"))
        note(f"On {sub}'s test engines, planning on P10 costs {1 - S['cost_plan_at_p10'] / S['cost_plan_at_p50']:.0%} less than planning on the median, "
             "because a late pull costs about nine times an early one.")
