import streamlit as st

st.set_page_config(page_title="SolarSaathi: rooftop solar advisor", page_icon=":material/solar_power:", layout="wide")

pages = [
    st.Page("app_pages/advisor.py", title="Is solar worth it?", icon=":material/solar_power:", default=True),
    st.Page("app_pages/assistant.py", title="Ask about the scheme", icon=":material/chat:"),
    st.Page("app_pages/model.py", title="How the model works", icon=":material/insights:"),
]
st.navigation(pages, position="top").run()
