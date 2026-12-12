"""PRAMAAN fleet console.   streamlit run dashboard/app.py"""
import shutil
from pathlib import Path

# One-time setup on the host: files were uploaded in batches (upload_1 ... upload_8).
# Merge them into the project root before anything else is imported.
_ROOT = Path(__file__).resolve().parent.parent
_MARK = _ROOT / ".merged"
if not _MARK.exists():
    for _u in sorted(_ROOT.glob("upload_*")):
        for _f in _u.rglob("*"):
            if _f.is_file():
                _t = _ROOT / _f.relative_to(_u)
                _t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(_f, _t)
    _MARK.write_text("ok")

import streamlit as st  # noqa: E402

st.set_page_config(page_title="PRAMAAN · fleet console", page_icon="🛠️", layout="wide", initial_sidebar_state="expanded")

from common import CSS, sidebar_brand, subsets, SUBSET_DESC  # noqa: E402

st.markdown(CSS, unsafe_allow_html=True)

if not subsets():
    st.error("No outputs found. Check that the outputs folder is in the repository.")
    st.stop()

pages = {
    "Fleet": [
        st.Page("views/overview.py", title="Fleet overview", icon=":material/dashboard:", default=True),
        st.Page("views/replay.py", title="Live replay", icon=":material/play_circle:"),
        st.Page("views/engine.py", title="Engine deep-dive", icon=":material/engineering:"),
        st.Page("views/planner.py", title="Planner queue", icon=":material/fact_check:"),
    ],
    "Try & plan": [
        st.Page("views/try_it.py", title="Try it yourself", icon=":material/science:"),
        st.Page("views/maintenance.py", title="Maintenance & value", icon=":material/calendar_month:"),
        st.Page("views/whatif.py", title="Agent what-if", icon=":material/tune:"),
    ],
    "Evidence": [
        st.Page("views/report_card.py", title="Model report card", icon=":material/insights:"),
        st.Page("views/data_quality.py", title="Data quality", icon=":material/cleaning_services:"),
        st.Page("views/mlops.py", title="MLOps: registry & drift", icon=":material/model_training:"),
    ],
}
nav = st.navigation(pages, position="top")

with st.sidebar:
    sidebar_brand()
    subs = subsets()
    if "subset" not in st.session_state:
        st.session_state.subset = subs[0]
    st.selectbox("Fleet (C-MAPSS subset)", subs, key="subset", format_func=lambda s: f"{s} · {SUBSET_DESC.get(s, '')}")
    st.caption("Pages that show one fleet use this choice. Fleet overview and the report card show all four.")

nav.run()
