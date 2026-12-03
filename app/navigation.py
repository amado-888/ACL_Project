# Page definitions shared by the entry point and the views (Member 4)
"""
Both views are pages in Streamlit's top navigation bar. The views import this
module to switch pages (st.switch_page needs a Page whose source and url_path
match the one registered in st.navigation; building a fresh one is fine).
"""

import streamlit as st


def chat_page() -> st.Page:
    from app import chat_view
    return st.Page(
        chat_view.render,
        title="Ask the graph",
        icon=":material/forum:",
        url_path="chat",
        default=True,
        help="Ask questions about drivers, teams, races, circuits, pit stops and seasons. "
             "Two models answer side by side from the same knowledge-graph results.",
    )


def prediction_page() -> st.Page:
    from app import prediction_view
    return st.Page(
        prediction_view.render,
        title="Podium prediction",
        icon=":material/emoji_events:",
        url_path="predict",
        help="Score one driver's pre-race situation with the Milestone 1 model and see "
             "which features the prediction relied on.",
    )
