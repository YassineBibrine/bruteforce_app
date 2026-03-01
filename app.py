"""
IIoT Brute Force Detector - Main Entry Point (Single-Page Router)
Groupe 5 - Master IA & Objets Connectés
"""

import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="IIoT Brute Force Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

from utils import apply_custom_css, init_session_state

apply_custom_css()
init_session_state()

# --- HIDE SIDEBAR COMPLETELY ---
st.markdown("""<style>
    [data-testid="stSidebar"] { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }
    button[kind="headerNoPadding"] { display: none !important; }
</style>""", unsafe_allow_html=True)

# --- GLOBAL HEADER ---
st.markdown("""
    <div class="page-header">
        <div class="page-header-title">
            <i class="fa-solid fa-shield-halved"></i> IIoT Brute Force Detector
        </div>
        <p class="page-header-sub">Groupe 5 &mdash; Master IA &amp; Objets Connectés</p>
    </div>
""", unsafe_allow_html=True)

# --- GLOBAL HORIZONTAL NAV BAR ---
selected = option_menu(
    menu_title=None,
    options=["Accueil", "Tableau de bord", "Prédiction", "Temps Réel"],
    icons=["house-fill", "bar-chart-line-fill", "search", "broadcast"],
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {
            "padding": "6px 12px",
            "background-color": "#0F1319",
            "border": "1px solid rgba(0, 230, 180, 0.1)",
            "border-radius": "14px",
            "margin-bottom": "20px",
        },
        "icon": {
            "color": "#5a6577",
            "font-size": "16px",
        },
        "nav-link": {
            "font-family": "'Inter', sans-serif",
            "font-size": "14px",
            "font-weight": "600",
            "color": "#8a95a8",
            "background-color": "transparent",
            "border-radius": "10px",
            "padding": "10px 22px",
            "margin": "0 4px",
            "--hover-color": "#1a2030",
        },
        "nav-link-selected": {
            "background-color": "rgba(0, 255, 255, 0.08)",
            "color": "#00ffff",
            "border": "1.5px solid #00ffff",
            "box-shadow": "0 0 18px rgba(0, 255, 255, 0.15)",
            "font-weight": "700",
        },
    },
)

st.markdown('<hr class="page-divider"/>', unsafe_allow_html=True)

# --- DYNAMIC PAGE ROUTING ---
if selected == "Accueil":
    from views.accueil import render
    render()

elif selected == "Tableau de bord":
    from views.tableau_de_bord import render
    render()

elif selected == "Prédiction":
    from views.prediction import render
    render()

elif selected == "Temps Réel":
    from views.temps_reel import render
    render()