from datetime import datetime

import pandas as pd
import streamlit as st

from common import OUT, current_subset, kpis, load_fleet, page_title, tag

sub = current_subset()
snap, met, _ = load_fleet(sub)
gate = met["info"]["gate"]
page_title(f"Planner queue · {sub}", "Only the cases the agent could not trust reach a human. Each decision is logged as a labelled example for the next retraining run.")
q = snap[snap.route == "PLANNER"].sort_values("ml_p10")
dec_file = OUT / "planner_decisions.csv"
done = pd.read_csv(dec_file) if dec_file.exists() else pd.DataFrame(columns=["subset", "engine"])
done_here = set(done[done.subset == sub].engine.astype(int)) if len(done) else set()
kpis([("Waiting for a human", f"{len(q) - len(done_here & set(q.unit))}", f"of {len(snap)} engines", "warn"),
      ("Decided", f"{len(done_here & set(q.unit))}", "logged for retraining", "good"),
      ("Handled automatically", f"{(snap.route != 'PLANNER').mean():.0%}", "no human needed", "")])
if len(q):
    left, right = st.columns([1, 2])
    with left:
        for r in q.itertuples():
            mark = "✅ " if r.unit in done_here else ""
            st.markdown(f'<div class="card" style="padding:8px 12px">{mark}{tag(r.severity)} <b>engine {r.unit}</b>'
                        f'<div class="muted">ML {r.ml_p50:.0f} ({r.ml_p10:.0f}–{r.ml_p90:.0f}) · physics {min(r.phys_p50, 999):.0f}</div></div>',
                        unsafe_allow_html=True)
    with right:
        u = st.selectbox("Open case", q.unit.tolist(), format_func=lambda x: f"engine {x}")
        r = q[q.unit == u].iloc[0]
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("ML witness", f"{r.ml_p50:.0f} cycles", help="calibrated 80% range")
            c1.caption(f"80% range {r.ml_p10:.0f}–{r.ml_p90:.0f}")
            c2.metric("Physics witness", f"{min(r.phys_p50, 999):.0f} cycles")
            c2.caption(f"P10–P90 {r.phys_p10:.0f}–{min(r.phys_p90, 999):.0f}")
            c3.metric("Evidence score", f"{r.evidence:.2f}")
            c3.caption(f"trust threshold {gate['e_max']:.2f}")
            st.warning("Why it is here: " + (r.reasons if isinstance(r.reasons, str) and r.reasons else "flagged by rule R2"))
            st.caption(f"Top drivers: {r.drivers}")
            note = st.text_input("Note (optional)", key=f"note_{sub}_{u}")
            a, b, c = st.columns(3)
            choice = None
            if a.button("Approve work order", type="primary", width="stretch"):
                choice = "approve"
            if b.button("Order inspection", width="stretch"):
                choice = "inspect"
            if c.button("Keep monitoring", width="stretch"):
                choice = "monitor"
            if choice:
                row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "subset": sub, "engine": int(u),
                                     "ml_p50": round(r.ml_p50, 1), "phys_p50": round(r.phys_p50, 1), "decision": choice, "note": note}])
                row.to_csv(dec_file, mode="a", header=not dec_file.exists(), index=False)
                st.success(f"Logged '{choice}' for engine {u}. It becomes a labelled example for the next retraining run.")
if dec_file.exists():
    st.markdown("**Decision log**")
    st.dataframe(pd.read_csv(dec_file).tail(15), width="stretch", hide_index=True)
