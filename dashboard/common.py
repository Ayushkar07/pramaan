"""Shared look, loaders and helpers for the PRAMAAN dashboard pages."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
EXT = OUT / "extras"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from pramaan import config as C  # noqa: E402

# ---------------------------------------------------------------- design tokens
NAVY, INK, MUTED, LINE, PANEL = "#0A2F5C", "#1F2A37", "#5B6B7F", "#E3E8EF", "#F5F8FB"
BLUE, ORANGE, TEAL, INDIGO, GREY = "#0B8FD6", "#E8642A", "#0F9D8A", "#4F5BD5", "#8A97A8"
SEV_COL = {"CRITICAL": "#C62828", "HIGH": "#E07B00", "MEDIUM": "#D9A400", "LOW": "#2E7D32"}
SEVS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
ROUTE_LBL = {"AUTO": "auto work order", "PLANNER": "planner review", "MONITOR": "monitor"}
SUBSET_DESC = {
    "FD001": "1 flight condition · HPC fault",
    "FD002": "6 flight conditions · HPC fault",
    "FD003": "1 flight condition · HPC + fan faults",
    "FD004": "6 flight conditions · HPC + fan faults",
}

CSS = f"""
<style>
.stAppDeployButton, #MainMenu {{display:none !important}}
header[data-testid="stHeader"] {{background: transparent}}
.block-container {{padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1400px}}
h1, h2, h3, h4 {{color: {NAVY}; letter-spacing: -0.01em}}
[data-testid="stSidebar"] {{background: {NAVY}}}
[data-testid="stSidebar"] * {{color: #E8EEF6}}
[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{border-color: rgba(255,255,255,.15)}}
[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{background: rgba(255,255,255,.08)}}
[data-testid="stSidebar"] a[aria-current="page"] {{background: rgba(255,255,255,.14) !important}}
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] [data-baseweb="select"] div {{color: {INK} !important; -webkit-text-fill-color: {INK}}}
[data-testid="stSidebar"] [data-baseweb="select"] > div {{background:#fff !important}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{color: {INK} !important; -webkit-text-fill-color: {INK} !important}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] {{background:#fff !important}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{fill: {INK} !important}}
[data-testid="stSidebar"] header, [data-testid="stSidebarNavItems"] header {{color: #9FB3CC !important}}
.brand {{display:flex; align-items:center; gap:10px; margin: 4px 0 2px 0}}
.brand .mark {{width:34px; height:34px; border-radius:9px; background: linear-gradient(135deg,{BLUE},{TEAL});
  display:flex; align-items:center; justify-content:center; font-weight:800; color:#fff; font-size:18px}}
.brand .name {{font-weight:800; font-size:20px; letter-spacing:.06em; color:#fff}}
.brand-sub {{font-size:12px; color:#9FB3CC !important; margin: 0 0 6px 2px}}
.hero {{background: linear-gradient(120deg, {NAVY} 0%, #0E4A86 60%, #0B6FA8 100%); color:#fff; border-radius:16px;
  padding: 22px 26px; margin-bottom: 14px}}
.hero h1 {{color:#fff; font-size: 28px; margin: 0 0 4px 0; padding:0}}
.hero p {{color:#D6E4F2; margin:0; font-size:15px}}
.hero .pill {{display:inline-block; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
  border-radius: 20px; padding: 3px 12px; font-size: 12.5px; margin: 10px 6px 0 0; color:#fff}}
.ptitle {{margin: 2px 0 2px 0}}
.ptitle h2 {{margin:0; padding:0; font-size: 26px}}
.ptitle p {{color:{MUTED}; margin: 2px 0 10px 0; font-size: 14.5px}}
.kpis {{display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 6px 0 12px 0}}
.kpi {{background:#fff; border:1px solid {LINE}; border-radius:12px; padding: 12px 14px;
  box-shadow: 0 1px 2px rgba(16,24,40,.05)}}
.kpi .l {{font-size: 12.5px; color:{MUTED}; font-weight:600}}
.kpi .v {{font-size: 27px; font-weight: 750; color:{NAVY}; line-height:1.15; margin-top:2px}}
.kpi .s {{font-size: 12px; color:{MUTED}; margin-top: 2px}}
.kpi.good .v {{color:#2E7D32}} .kpi.bad .v {{color:#C62828}} .kpi.warn .v {{color:#E07B00}}
.tag {{display:inline-block; padding: 1px 9px; border-radius: 10px; color:#fff; font-size: 12px; font-weight: 700; letter-spacing:.02em}}
.chip {{display:inline-block; padding: 1px 9px; border-radius: 10px; font-size: 12px; font-weight:600;
  background:{PANEL}; color:{NAVY}; border:1px solid {LINE}; margin-right:4px}}
.card {{background:#fff; border:1px solid {LINE}; border-radius:12px; padding: 14px 16px; margin-bottom: 10px}}
.card h4 {{margin: 0 0 6px 0; font-size: 15.5px}}
.muted {{color:{MUTED}; font-size: 13px}}
.grid {{display:grid; grid-template-columns: repeat(auto-fill, minmax(15px, 1fr)); gap: 3px; margin: 6px 0}}
.tile {{height:15px; border-radius:3px; position:relative}}
.grid.big {{grid-template-columns: repeat(auto-fill, minmax(24px, 1fr)); gap: 4px}}
.grid.big .tile {{height:24px; border-radius:4px}}
.grid.big .tile.x::after {{font-size:16px; line-height:23px}}
.tile.x::after {{content:"×"; position:absolute; inset:0; color:#fff; font-size:13px; line-height:14px; text-align:center; font-weight:800}}
.tile.svc {{background: repeating-linear-gradient(45deg, #6B7BD8, #6B7BD8 3px, #8E9AE3 3px, #8E9AE3 6px)}}
.legend span {{display:inline-flex; align-items:center; gap:5px; margin-right:14px; font-size:12.5px; color:{MUTED}}}
.legend i {{width:12px; height:12px; border-radius:3px; display:inline-block}}
.steps {{display:grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin: 6px 0 14px 0}}
.step {{background:#fff; border:1px solid {LINE}; border-top: 4px solid {BLUE}; border-radius: 10px; padding: 10px 12px}}
.step b {{color:{NAVY}; font-size: 14px}}
.step div {{color:{MUTED}; font-size: 12.5px; margin-top: 3px}}
.feed {{max-height: 430px; overflow-y: auto; padding-right: 4px}}
.ev {{border-left: 4px solid {GREY}; background:#fff; border-radius: 6px; padding: 6px 10px; margin-bottom: 6px;
  font-size: 13px; box-shadow: 0 1px 1px rgba(16,24,40,.04)}}
.ev .t {{color:{MUTED}; font-size: 11.5px}}
.rule {{border:1px solid {LINE}; border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; background:#fff; font-size: 13px}}
.rule.on {{border: 2px solid {NAVY}; background: #EEF4FB}}
.rule.skip {{opacity: .55}}
.flow {{display:flex; flex-wrap:wrap; gap: 8px; align-items:stretch}}
.flow .box {{flex: 1 1 150px; background:#fff; border:1px solid {LINE}; border-radius: 10px; padding: 10px 12px; font-size: 13px}}
.flow .box b {{color:{NAVY}}}
.flow .box.alert {{border-color: #E8642A; background:#FFF4EE}}
.flow .box.ok {{border-color: #9BD3A5; background:#F2FBF4}}
@media (max-width: 900px) {{ .steps {{grid-template-columns: 1fr 1fr}} }}
</style>
"""


# ---------------------------------------------------------------- small UI helpers
def tag(sev):
    return f'<span class="tag" style="background:{SEV_COL.get(sev, GREY)}">{sev}</span>'


def page_title(title, sub=""):
    st.markdown(f'<div class="ptitle"><h2>{title}</h2><p>{sub}</p></div>', unsafe_allow_html=True)


def kpis(items):
    """items: list of (label, value, sub, tone) with tone in '', 'good', 'bad', 'warn'."""
    html = "".join(f'<div class="kpi {t}"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                   for l, v, s, t in items)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def style(fig, h=320, title=None, legend_bottom=True, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40 if title else 12, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=12.5), title=dict(text=title, font=dict(size=15, color=NAVY)) if title else None,
                      hoverlabel=dict(bgcolor="white"), **kw)
    if legend_bottom:
        fig.update_layout(legend=dict(orientation="h", y=-0.34 if kw.get("xaxis_title") else -0.2, x=0, yanchor="top"))
    fig.update_xaxes(gridcolor="#EEF2F6", zerolinecolor="#DDE3EA")
    fig.update_yaxes(gridcolor="#EEF2F6", zerolinecolor="#DDE3EA")
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def current_subset():
    return st.session_state.get("subset", "FD001")


# ---------------------------------------------------------------- loaders
def subsets():
    return sorted(p.name for p in OUT.glob("FD00*") if (p / "metrics.json").exists())


@st.cache_data(show_spinner=False)
def load_fleet(sub):
    d = OUT / sub
    snap = pd.read_csv(d / "fleet_snapshot.csv")
    met = json.loads((d / "metrics.json").read_text())
    packed = d / "work_orders.json"
    if packed.exists():
        wos = json.loads(packed.read_text())
    else:
        wos = {p.stem: json.loads(p.read_text()) for p in (d / "work_orders").glob("*.json")}
    return snap, met, wos


@st.cache_data(show_spinner=False)
def load_hist(sub, which="test"):
    return pd.read_parquet(OUT / sub / f"{which}_history.parquet")


@st.cache_data(show_spinner=False)
def load_all_snaps():
    out = []
    for s in subsets():
        snap, _, _ = load_fleet(s)
        out.append(snap.assign(subset=s))
    return pd.concat(out, ignore_index=True)


@st.cache_data(show_spinner=False)
def load_all_val():
    out = []
    for s in subsets():
        v = load_hist(s, "val")
        out.append(v.assign(subset=s))
    return pd.concat(out, ignore_index=True)


@st.cache_data(show_spinner=False)
def load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_resource(show_spinner=False)
def load_bundle(sub):
    import joblib
    p = OUT / sub / "bundle.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def gates():
    return {s: load_fleet(s)[1]["info"]["gate"] for s in subsets()}


# ---------------------------------------------------------------- agent replica (vectorised) for what-if
def band_vec(v, crit=C.SEV_CRITICAL, high=C.SEV_HIGH, med=C.SEV_MEDIUM):
    v = np.asarray(v, float)
    return np.where(v <= crit, "CRITICAL", np.where(v <= high, "HIGH", np.where(v <= med, "MEDIUM", "LOW")))


def triage_vec(df, s_w, s_g, e_max, crit=C.SEV_CRITICAL, high=C.SEV_HIGH, med=C.SEV_MEDIUM, safety_auto=True):
    """Same rules R1-R5 as pramaan/agent.py, vectorised so thresholds can be changed live.
    s_w, s_g, e_max may be scalars or per-row arrays (each subset has its own calibrated gate)."""
    p10, p50, p90 = (df[c].to_numpy(float) for c in ("ml_p10", "ml_p50", "ml_p90"))
    phys = np.minimum(df["phys_p50"].to_numpy(float), C.RUL_CAP)
    E = (p90 - p10) / s_w + np.abs(phys - p50) / s_g
    worst = np.minimum(phys, p10)
    actionable = worst <= med
    cor = (E <= e_max) | ~actionable
    bad = df["bad_data"].astype(bool).to_numpy()
    unseen = ~df["regime_ok"].astype(bool).to_numpy()
    onset = df["onset_flag"].astype(bool).to_numpy()
    sev = np.full(len(df), "LOW", dtype=object)
    route = np.full(len(df), "MONITOR", dtype=object)
    rule = np.full(len(df), "R5", dtype=object)
    r1 = worst <= crit
    r2 = ~r1 & (~cor | bad | unseen)
    if not safety_auto:          # without the safety rule, critical cases are also held for review when contested
        r2 = (~cor | bad | unseen)
        r1 = r1 & ~r2
    r3 = ~r1 & ~r2 & (p10 <= high)
    r4 = ~r1 & ~r2 & ~r3 & (onset | (p10 <= med))
    sev[r1], route[r1], rule[r1] = "CRITICAL", "AUTO", "R1"
    b = band_vec(p10, crit, high, med)
    sev[r2], route[r2], rule[r2] = b[r2], "PLANNER", "R2"
    sev[r3], route[r3], rule[r3] = "HIGH", "AUTO", "R3"
    sev[r4], route[r4], rule[r4] = "MEDIUM", "AUTO", "R4"
    return pd.DataFrame({"severity": sev, "route": route, "rule": rule, "corroborated": cor, "evidence": E}, index=df.index)


def sidebar_brand():
    st.sidebar.markdown('<div class="brand"><div class="mark">P</div><div class="name">PRAMAAN</div></div>'
                        '<div class="brand-sub">Evidence-gated self-healing maintenance</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- more helpers
NAME_TO_SENSOR = {v: k for k, v in C.SENSOR_NAMES.items()}


def task_type(drivers):
    """HPC or FAN, using the same rule as pramaan/agent.py, from a drivers string like 'Ps30 (-26.8), BPR (-8.8)'."""
    if not isinstance(drivers, str):
        return "HPC"
    names = [NAME_TO_SENSOR.get(d.split(" (")[0].strip(), "") for d in drivers.split(",")]
    hpc = sum(s in C.HPC_SENSORS for s in names)
    fan = sum(s in C.FAN_SENSORS for s in names)
    return "FAN" if fan > hpc else "HPC"


def tile_grid(df, title=None):
    """Health grid: one tile per engine, coloured by severity, × when the witnesses disagree."""
    tiles = []
    for r in df.sort_values(["ml_p10"]).itertuples():
        cls = "tile" + ("" if r.corroborated else " x")
        tip = f"engine {r.unit} · {r.severity} · RUL P10–P90 {r.ml_p10:.0f}–{r.ml_p90:.0f} · physics {min(r.phys_p50, 999):.0f} · {ROUTE_LBL[r.route]}"
        tiles.append(f'<div class="{cls}" style="background:{SEV_COL[r.severity]}" title="{tip}"></div>')
    head = f'<div class="muted" style="margin-top:4px"><b style="color:{NAVY}">{title}</b></div>' if title else ""
    return head + f'<div class="grid">{"".join(tiles)}</div>'


def legend_html(extra=()):
    items = [(SEV_COL[s], s.title()) for s in SEVS] + list(extra)
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items) + \
           '<span><b style="color:#fff;background:#888;border-radius:3px;padding:0 3px">×</b> witnesses disagree → human</span></div>'


def note(text):
    st.markdown(f'<div class="muted" style="margin:-4px 0 8px 0">{text}</div>', unsafe_allow_html=True)
