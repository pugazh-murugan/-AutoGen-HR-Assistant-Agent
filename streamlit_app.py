"""Streamlit entry point: `streamlit run streamlit_app.py`."""

import streamlit as st

st.set_page_config(page_title="HR assistant", page_icon=":material/support_agent:")

page = st.navigation(
    [
        st.Page("app_pages/assistant.py", title="Assistant", icon=":material/chat:", default=True),
        st.Page("app_pages/hr_data.py", title="HR data and tools", icon=":material/database:"),
    ]
)
page.run()
