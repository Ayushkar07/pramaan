"""Live replay: held-out engines (never used for training) fly cycle by cycle; the agent reacts in real time."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import C, NAVY, SEV_COL, SEVS, GREY, current_subset, kpis, load_hist, page_title, show, style, subsets

page_title("Live replay · mission control",
           "Held-out engines that the models never saw fly cycle by cycle. Press play and watch the agent raise work orders "
           "and pull engines into the shop before they fail.")

c0, c1, c2, c3 = st.columns([1.3, 1, 1, 1.2])
scope = c0.radio("Fleet", ["Selected fleet", "All four fleets"], horizontal=True, label_visibility="collapsed")
speed = c3.select_slider("Speed", ["slow", "normal", "fast"], value="normal")
STEP = {"slow": 1, "normal": 3, "fast": 6}[speed]
subs = [current_subset()] if scope == "Selected fleet" else subsets()


@st.cache_data(show_spinner=False)
def build(subs):
    """Each engine starts the replay already part-way through its life (a real fleet has mixed ages)."""
    rng = np.random.default_rng(7)
    eng, frames = [], []
    for s in subs:
        v = load_hist(s, "val").sort_values(["unit", "cycle"])
        for u, h in v.groupby("unit"):
            L = int(h.cycle.max())
            start = int(rng.integers(1, max(2, int(L * 0.55))))
            eng.append({"key": f"{s}-{u}", "subset": s, "unit": int(u), "life": L, "start": start})
            frames.append(h.assign(key=f"{s}-{u}", subset=s))
    E = pd.DataFrame(eng).set_index("key")
    H = pd.concat(frames, ignore_index=True)
    T = int((E.life - E.start).max()) + 6
    # shop visit: first CRITICAL auto work order, engine leaves service at the work order's due point
    shop, events = {}, []
    for key, h in H.groupby("key"):
        e = E.loc[key]
        h = h[h.cycle >= e.start]
        crit = h[(h.severity == "CRITICAL") & (h.route == "AUTO")]
        if len(crit):
            r = crit.iloc[0]
            due = max(0, int(np.floor(min(r.ml_p10, min(r.phys_p50, C.RUL_CAP)) - C.LEAD_CYCLES)))
            shop[key] = min(int(r.cycle) + due, e.life)
        seen = set()
        for r in h.itertuples():
            t = int(r.cycle - e.start)
            if key in shop and r.cycle > shop[key]:
                break
            tagk = (r.severity, r.route)
            if r.route == "PLANNER" and "PLANNER" not in seen:
                seen.add("PLANNER")
                events.append((t, key, "PLANNER", f"sent to planner · {str(r.reasons)[:70]}"))
            if r.route == "AUTO" and r.severity not in seen and r.severity in ("MEDIUM", "HIGH", "CRITICAL"):
                seen.add(r.severity)
                kind = {"MEDIUM": "inspection work order", "HIGH": "HIGH work order", "CRITICAL": "CRITICAL work order"}[r.severity]
                events.append((t, key, r.severity, f"{kind} · RUL {r.ml_p10:.0f}–{r.ml_p90:.0f} · true {int(r.rul)} (benchmark)"))
        if key in shop:
            events.append((int(shop[key] - e.start), key, "SHOP", f"pulled into the shop with {int(e.life - shop[key])} cycles of life left"))
        else:
            events.append((int(e.life - e.start), key, "FAIL", "FAILED IN SERVICE without a work order"))
    E["shop"] = pd.Series(shop)
    ev = pd.DataFrame(events, columns=["t", "key", "kind", "text"]).sort_values(["t", "kind"])
    # per-clock state for every engine
    states = np.full((len(E), T + 1), "", dtype=object)
    sev_at = {k: h.set_index("cycle") for k, h in H.groupby("key")}
    for i, (key, e) in enumerate(E.iterrows()):
        h = sev_at[key]
        end = e.shop if pd.notna(e.shop) else e.life
        for t in range(T + 1):
            c = e.start + t
            if c > end:
                states[i, t] = "SHOP" if pd.notna(e.shop) else "FAIL"
            elif c in h.index:
                r = h.loc[c]
                states[i, t] = r.severity + ("|X" if not r.corroborated else "")
    return E, ev, states, T


E, ev, states, T = build(tuple(subs))
if "rp_t" not in st.session_state or st.session_state.get("rp_scope") != tuple(subs):
    st.session_state.rp_t, st.session_state.rp_play, st.session_state.rp_scope = 0, False, tuple(subs)

if c1.button("⏸ Pause" if st.session_state.rp_play else "▶ Play", type="primary", width="stretch"):
    st.session_state.rp_play = not st.session_state.rp_play
    if st.session_state.rp_t >= T:
        st.session_state.rp_t = 0
    st.rerun()
if c2.button("⟲ Restart", width="stretch"):
    st.session_state.rp_t, st.session_state.rp_play = 0, False
    st.rerun()

TILE = {"CRITICAL": SEV_COL["CRITICAL"], "HIGH": SEV_COL["HIGH"], "MEDIUM": SEV_COL["MEDIUM"], "LOW": SEV_COL["LOW"], "": "#DDE3EA"}
ICON = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "PLANNER": "🧑‍🔧", "SHOP": "🛠️", "FAIL": "💥"}

counts = np.zeros((T + 1, 6))
for j, k in enumerate(SEVS + ["SHOP", "FAIL"]):
    counts[:, j] = (np.char.startswith(states.astype(str), k)).sum(axis=0)


@st.fragment(run_every=0.7 if st.session_state.rp_play else None)
def board():
    if st.session_state.rp_play:
        st.session_state.rp_t = min(T, st.session_state.rp_t + STEP)
        if st.session_state.rp_t >= T:
            st.session_state.rp_play = False
    t = st.session_state.rp_t
    col = states[:, t]
    happened = ev[ev.t <= t]
    flying = int(sum(1 for s in col if s and s not in ("SHOP", "FAIL")))
    kpis([
        ("Fleet clock", f"cycle {t}", f"of {T} · {len(E)} engines", ""),
        ("Flying", f"{flying}", "engines in service", ""),
        ("Work orders raised", f"{int(happened.kind.isin(['MEDIUM', 'HIGH', 'CRITICAL']).sum())}", "automatic, no human", ""),
        ("Planner reviews", f"{int((happened.kind == 'PLANNER').sum())}", "witnesses disagreed or bad data", "warn"),
        ("Pulled into shop", f"{int((happened.kind == 'SHOP').sum())}", "before failure", "good"),
        ("Failures in service", f"{int((happened.kind == 'FAIL').sum())}", "engine broke with no work order", "bad" if (happened.kind == "FAIL").any() else "good"),
    ])
    g, f = st.columns([1.6, 1])
    with g:
        tiles = []
        for (key, e), s in zip(E.iterrows(), col):
            if s == "SHOP":
                tiles.append(f'<div class="tile svc" title="{key} · in the shop"></div>')
            elif s == "FAIL":
                tiles.append(f'<div class="tile" style="background:#111" title="{key} · failed"></div>')
            else:
                sev, x = (s.split("|") + [""])[:2]
                tiles.append(f'<div class="tile{" x" if x else ""}" style="background:{TILE.get(sev, "#DDE3EA")}" title="{key} · cycle {e.start + t} · {sev}"></div>')
        st.markdown('<div class="grid big">' + "".join(tiles) + "</div>"
                    '<div class="legend" style="margin-top:6px"><span><i style="background:#2E7D32"></i>Low</span><span><i style="background:#D9A400"></i>Medium</span>'
                    '<span><i style="background:#E07B00"></i>High</span><span><i style="background:#C62828"></i>Critical</span>'
                    '<span><i style="background:repeating-linear-gradient(45deg,#6B7BD8,#6B7BD8 3px,#8E9AE3 3px,#8E9AE3 6px)"></i>in the shop</span>'
                    '<span><i style="background:#111"></i>failed in service</span><span>× = witnesses disagree</span></div>', unsafe_allow_html=True)
        fig = go.Figure()
        x = np.arange(T + 1)
        for j, (k, c) in enumerate(zip(SEVS + ["SHOP", "FAIL"], [SEV_COL[s] for s in SEVS] + ["#7C88DD", "#111"])):
            y = np.where(x <= t, counts[:, j], np.nan)
            fig.add_scatter(x=x, y=y, stackgroup="one", name=k.title() if k != "SHOP" else "in shop", line=dict(width=0.5, color=c), fillcolor=c)
        fig.add_vline(x=t, line=dict(color=NAVY, width=1, dash="dot"))
        show(style(fig, 250, "Fleet state over time (x = fleet clock, cycles)", xaxis_range=[0, T], yaxis_title="engines"))
    with f:
        st.markdown("**Agent log**")
        rows = []
        for r in happened.sort_values("t", ascending=False).head(60).itertuples():
            colr = {"CRITICAL": SEV_COL["CRITICAL"], "HIGH": SEV_COL["HIGH"], "MEDIUM": SEV_COL["MEDIUM"], "PLANNER": "#E8642A",
                    "SHOP": "#4F5BD5", "FAIL": "#111"}[r.kind]
            rows.append(f'<div class="ev" style="border-left-color:{colr}"><div class="t">cycle {r.t} · engine {r.key}</div>'
                        f'{ICON[r.kind]} {r.text}</div>')
        st.markdown('<div class="feed" style="max-height:520px">' + ("".join(rows) or '<div class="muted">Press play to start.</div>') + "</div>",
                    unsafe_allow_html=True)


board()
if not st.session_state.rp_play:
    v = st.slider("Scrub the clock", 0, T, value=int(st.session_state.rp_t))
    if v != st.session_state.rp_t:
        st.session_state.rp_t = v
        st.rerun()
st.caption("Engines are the held-out validation engines of each subset (run to failure, never used for training or calibration). "
           "Each starts part-way through its life. An engine leaves service at the due point of its first CRITICAL work order. "
           "True RUL is shown only because this is a benchmark; the agent never sees it.")
