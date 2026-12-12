"""Streamlit-cached wrappers around the slow pieces, shared by every page."""

import streamlit as st

from .model import load_model, monthly_yield_per_kw
from .nasa import fetch_hourly
from .rag import KnowledgeBase


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()


@st.cache_data(show_spinner="Downloading three years of NASA sunlight data...", max_entries=50)
def get_hourly(lat: float, lon: float):
    return fetch_hourly(lat, lon)


@st.cache_data(max_entries=200)
def get_monthly_yield(lat: float, lon: float, derate: float) -> list[float]:
    return monthly_yield_per_kw(get_hourly(lat, lon), get_model(), derate).tolist()
