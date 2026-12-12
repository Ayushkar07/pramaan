"""PRAMAAN fleet console.   streamlit run dashboard/app.py"""
import streamlit as st

st.set_page_config(page_title="PRAMAAN · fleet console", page_icon="🛠️", layout="wide", initial_sidebar_state="expanded")

from common import CSS, sidebar_brand, subsets, SUBSET_DESC  # noqa: E402

st.markdown(CSS, unsafe_allow_html=True)

if not subsets():
    st.error("No outputs yet. Run `python run.py` first (about 9 minutes for all four subsets).")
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
