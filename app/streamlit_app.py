# Main entry point (view switcher: Chat vs. Prediction)
"""
Run from the project root:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# `streamlit run app/streamlit_app.py` puts app/ on sys.path, not the project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.navigation import chat_page, prediction_page  # noqa: E402
from app.session_cache import init_session  # noqa: E402

st.set_page_config(page_title="F1 Graph-RAG Assistant", page_icon=":material/sports_motorsports:", layout="wide")
init_session()

page = st.navigation([chat_page(), prediction_page()], position="top")
page.run()
