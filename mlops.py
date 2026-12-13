"""MLOps: model registry (champion / challenger / previous, rollback), drift heatmap and the retraining run."""
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, EXT, OUT, NAVY, BLUE, ORANGE, TEAL, GREY, SEV_COL, kpis, load_json, note, page_title, show, style)

page_title("MLOps · registry, drift & retraining", "Every model is versioned in MLflow. The monitor watches for drift without waiting for failures, "
                                                   "retrains a challenger, and promotes it only if it beats the champion on engines it never saw.")
log = load_json(OUT / "mlops" / "retrain_log.json")
reg = load_json(EXT / "registry.json") or []


def mlflow_client():
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
        return MlflowClient()
    except Exception:
        return None


cl = mlflow_client() if (OUT / "mlflow.db").exists() else None


def live_aliases():
    if cl is not None:
        try:
            return {a: int(v) for a, v in cl.get_registered_model("pramaan-fleet").aliases.items()}
        except Exception:
            pass
    st.session_state.setdefault("fleet_aliases", {a: r["version"] for r in reg if r["model"] == "pramaan-fleet" for a in r["aliases"]})
    return st.session_state.fleet_aliases


t1, t2, t3 = st.tabs(["🔁 Retraining run", "🗂️ Model registry", "🌡️ Drift heatmap"])

with t1:
    if log:
        steps = log["steps"]
        mons = [s for s in steps if s["step"].startswith("monitor")]
        tr = [s for s in steps if s["step"].startswith(("train", "retrain"))]
        v1, v2 = tr[0]["heldout"], tr[1]["heldout"]
        boxes = [
            ("ok", "1 · Champion v1", "trained on FD001 engines (compressor fault only)"),
            ("ok", "2 · Batch 1: 20 FD001 engines", f"disagreement {mons[0]['disagreement_rate']:.0%} · drift {mons[0]['psi_drifted_share']:.0%} of features → quiet"),
            ("alert", "3 · Batch 2: 50 FD003 engines", f"new fan fault: disagreement {mons[1]['disagreement_rate']:.0%} vs 20% normal · "
                                                     f"{len(mons[1]['psi_drifted_features'])}/20 features drifted → RETRAIN"),
            ("alert", "4 · Challenger v2 + gate", "retrained on FD001 + batch 2; must beat v1 on held-out validation engines, keep coverage, add no misses"),
            ("ok", "5 · Promoted", f"error score per engine {v1['nasa_score_per_engine']:.2f} → {v2['nasa_score_per_engine']:.2f}; v1 kept as 'previous'"),
            ("ok", "6 · Batch 3: 50 new FD003", f"disagreement back to {mons[2]['disagreement_rate']:.0%} → quiet"),
        ]
        st.markdown('<div class="flow">' + "".join(f'<div class="box {c}"><b>{t}</b><br><span class="muted">{d}</span></div>' for c, t, d in boxes) + "</div>",
                    unsafe_allow_html=True)
        kpis([("Error score per engine", f"{v2['nasa_score_per_engine']:.2f}", f"was {v1['nasa_score_per_engine']:.2f} (v1)", "good"),
              ("RMSE (held-out)", f"{v2['rmse']:.1f}", f"was {v1['rmse']:.1f}", "good"),
              ("80% range coverage", f"{v2['coverage_80']:.0%}", f"was {v1['coverage_80']:.0%}", "good"),
              ("Urgent missed", f"{v2['missed_urgent']}", f"was {v1['missed_urgent']}", "good"),
              ("Time to retrain", f"{tr[1]['seconds']} s", "fully automatic, no manual step", "")])
        short = ["batch 1 · FD001", "batch 2 · FD003", "batch 3 · after retrain"]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=short, y=[m["disagreement_rate"] for m in mons], marker_color=[ORANGE if m["retrain"] else BLUE for m in mons],
                                   text=[f"{m['disagreement_rate']:.0%}" for m in mons], textposition="outside"))
            fig.add_hline(y=C.REVIEW_BUDGET + C.DISAGREE_DELTA, line=dict(color="#C62828", dash="dash"), annotation_text="retrain<br>trigger 30%",
                          annotation_position="right")
            fig.add_hline(y=C.REVIEW_BUDGET, line=dict(color=GREY, dash="dot"), annotation_text="normal 20%", annotation_position="right")
            show(style(fig, 320, "No labels needed: how often the two witnesses disagree", legend_bottom=False, yaxis_tickformat=".0%", yaxis_range=[0, 0.5]).update_layout(margin=dict(r=90)))
        with c2:
            fig = go.Figure(go.Bar(x=short, y=[m.get("coverage_80", np.nan) for m in mons], marker_color=NAVY,
                                   text=[f"{m.get('coverage_80', 0):.0%}" for m in mons], textposition="outside"))
            fig.add_hline(y=C.COVERAGE_MIN, line=dict(color="#C62828", dash="dash"), annotation_text="minimum<br>70%", annotation_position="right")
            show(style(fig, 320, "Once failures are known: truth inside the 80% range", legend_bottom=False, yaxis_tickformat=".0%", yaxis_range=[0, 1.05]).update_layout(margin=dict(r=90)))
        pt = pd.DataFrame({f"v1 on {k.replace('_test', ' test')}": tr[0]["per_test"][k] for k in tr[0]["per_test"]} |
                          {f"v2 on {k.replace('_test', ' test')}": tr[1]["per_test"][k] for k in tr[1]["per_test"]}).T
        va1, va2 = tr[0].get("validation"), tr[1].get("validation")
        if va1 and va2:
            st.markdown(f"**Promotion gate (decided on held-out validation engines, never trained on):** error score per engine "
                        f"{va1['nasa_score_per_engine']:.2f} → {va2['nasa_score_per_engine']:.2f} · coverage {va1['coverage_80']:.0%} → {va2['coverage_80']:.0%} · "
                        f"urgent missed {va1['missed_urgent']} → {va2['missed_urgent']}")
        st.markdown("**Official NASA test engines, scored once after the decision**")
        show_cols = ["rmse", "nasa_score", "coverage_80", "route_planner", "missed_urgent"]
        st.dataframe(pt[show_cols].rename(columns={"rmse": "RMSE", "nasa_score": "NASA score", "coverage_80": "coverage", "route_planner": "planner rate",
                                                   "missed_urgent": "urgent missed"}).style.format(precision=2), width="stretch")
        gate = tr[1]["gate"]
        st.markdown(" ".join(f'<span class="chip">{"✅" if ok else "❌"} {k.replace("_", " ")}</span>' for k, ok in gate.items()), unsafe_allow_html=True)

with t2:
    al = live_aliases()
    st.markdown("**Fleet model (`pramaan-fleet`)** · aliases are live in the MLflow registry" if cl else "**Fleet model** · registry snapshot")
    fleet = [r for r in reg if r["model"] == "pramaan-fleet"]
    cols = st.columns(len(fleet) or 1)
    for col, r in zip(cols, fleet):
        tags = [a for a, v in al.items() if v == r["version"]]
        m = r["metrics"]
        with col:
            with st.container(border=True):
                st.markdown(f"### v{r['version']} " + " ".join(f'<span class="tag" style="background:{ {"champion": "#2E7D32", "challenger": "#E8642A", "previous": GREY}.get(a, NAVY)}">{a}</span>'
                                                                for a in sorted(tags)), unsafe_allow_html=True)
                st.caption(f"run {r['run_name']} · {r['run_id'][:8]} · created {datetime.fromtimestamp(r['created'] / 1000):%d %b %Y %H:%M}")
                st.markdown(f"Held-out error score **{m.get('heldout_nasa_score_per_engine', np.nan):.2f}** · RMSE **{m.get('heldout_rmse', np.nan):.1f}** · "
                            f"coverage **{m.get('heldout_coverage_80', np.nan):.0%}**")
                if "champion" not in tags:
                    if st.button(f"Make v{r['version']} champion (rollback)" if r["version"] < max(x["version"] for x in fleet) else f"Promote v{r['version']} to champion",
                                 key=f"promote_{r['version']}", width="stretch"):
                        old = al.get("champion")
                        try:
                            if cl is None:
                                raise RuntimeError("MLflow not available")
                            cl.set_registered_model_alias("pramaan-fleet", "champion", str(r["version"]))
                            if old is not None:
                                cl.set_registered_model_alias("pramaan-fleet", "previous", str(old))
                        except Exception:
                            st.session_state.fleet_aliases = {**al, "champion": r["version"], **({"previous": old} if old else {})}
                        f = OUT / "mlops" / "alias_log.csv"
                        pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "model": "pramaan-fleet", "champion": r["version"], "previous": old}]) \
                            .to_csv(f, mode="a", header=not f.exists(), index=False)
                        st.rerun()
    note("A serving process would load `models:/pramaan-fleet@champion`, so a rollback is one alias change with no redeploy, and old versions are never deleted. "
         "In this console the alias change is recorded in the registry (or simulated in the session when no MLflow store is attached); "
         "the other pages run on the per-fleet models, so a rollback here does not change their predictions.")
    st.markdown("**Per-fleet models**")
    rows = [{"model": r["model"], "version": r["version"], "aliases": ", ".join(r["aliases"]), "run": r["run_name"],
             "test RMSE": r["metrics"].get("test_rmse"), "NASA score": r["metrics"].get("test_nasa_score"), "coverage": r["metrics"].get("test_coverage_80"),
             "data sha256": r["params"].get("data_sha256"), "features": r["params"].get("n_features")} for r in reg if r["model"] != "pramaan-fleet"]
    st.dataframe(pd.DataFrame(rows).style.format({"test RMSE": "{:.2f}", "NASA score": "{:.0f}", "coverage": "{:.0%}"}), hide_index=True, width="stretch")
    st.caption("Each version stores its parameters, metrics, data fingerprint and the full model bundle, so any work order can be traced back to "
               "the exact model and data that produced it. Open the raw MLflow UI with `mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db`.")
    f = OUT / "mlops" / "alias_log.csv"
    if f.exists():
        st.markdown("**Alias changes made from this console**")
        st.dataframe(pd.read_csv(f).tail(10), hide_index=True, width="stretch")

with t3:
    d = load_json(EXT / "drift.json")
    if d:
        feats = d["features"][:24]
        names = list(d["batches"])
        Z = np.array([[d["batches"][b].get(f) if d["batches"][b].get(f) is not None else np.nan for f in feats] for b in names])
        fig = go.Figure(go.Heatmap(z=Z, x=feats, y=["batch 1 · FD001", "batch 2 · FD003", "batch 3 · after retrain"],
                                   colorscale=[[0, "#F2FBF4"], [0.2 / 0.6, "#FFE8A3"], [0.5, "#F5A25D"], [1, "#C62828"]], zmin=0, zmax=0.6,
                                   text=np.round(Z, 2), texttemplate="%{text}", textfont=dict(size=10), colorbar=dict(title="PSI")))
        show(style(fig, 330, "Feature drift (PSI) for the features the model relies on most", legend_bottom=False, xaxis_tickangle=-45))
        note(f"PSI compares each feature's distribution with what the model was trained on. Above {d['psi_alert']} counts as drifted. "
             "Batch 2 (the unseen fan fault) lights up the fan and bypass features; after retraining, batch 3 is measured against the new champion and calms down. "
             "Drift alone is noisy, so the retraining trigger also needs the label-free witness-disagreement signal.")
