"""
IIoT Brute Force Detector - Main Entry Point
Groupe 5 - Master IA & Objets Connectés
"""

import streamlit as st

st.set_page_config(
    page_title="IIoT Brute Force Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

from utils import apply_custom_css, init_session_state

apply_custom_css()
init_session_state()

# --- HEADER ---
st.markdown("""
    <div class="page-header">
        <div class="page-header-title">
            <i class="fa-solid fa-shield-halved"></i> IIoT Brute Force Detector
        </div>
        <p class="page-header-sub">Groupe 5 &mdash; Master IA &amp; Objets Connectés</p>
    </div>
    <hr class="page-divider"/>
""", unsafe_allow_html=True)

# --- WELCOME BOX ---
st.markdown("""
    <div class="welcome-box">
        <h1 class="welcome-title">Bienvenue sur IIoT Security Platform</h1>
        <p class="welcome-subtitle">
            Plateforme d'analyse prédictive des attaques Brute Force.<br>
            Intelligence artificielle et machine learning pour anticiper les<br>
            comportements malveillants et sécuriser vos réseaux IIoT.
        </p>
    </div>
""", unsafe_allow_html=True)

# --- NAVIGATION CARDS ---
st.markdown('<div class="section-title"><i class="fa-solid fa-compass"></i> Navigation</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-house"></i></div>
            <div class="feature-title">Accueil</div>
            <div class="feature-desc">Présentation du projet et vue d'ensemble</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/1_🏠_Accueil.py", label="Aller à l'Accueil")

with col2:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-chart-line"></i></div>
            <div class="feature-title">Tableau de bord</div>
            <div class="feature-desc">Statistiques et visualisations interactives</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/2_📊_Tableau_de_bord.py", label="Voir le Dashboard")

with col3:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-magnifying-glass-chart"></i></div>
            <div class="feature-title">Prédiction</div>
            <div class="feature-desc">Analyse avec pipeline SMOTE &amp; Bruit</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/3_🔍_Prediction.py", label="Faire une Prédiction")

with col4:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-satellite-dish"></i></div>
            <div class="feature-title">Temps Réel</div>
            <div class="feature-desc">Simulation de détection live paquet par paquet</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/4_🔴_Temps_Reel.py", label="Simulation Live")

# --- STATS ---
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-title"><i class="fa-solid fa-chart-bar"></i> Statistiques Globales</div>', unsafe_allow_html=True)

stat1, stat2, stat3 = st.columns(3)

with stat1:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.total_predictions}</div>
            <div class="metric-label">Prédictions réalisées</div>
        </div>
    """, unsafe_allow_html=True)

with stat2:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.total_attacks}</div>
            <div class="metric-label">Attaques détectées</div>
        </div>
    """, unsafe_allow_html=True)

with stat3:
    st.markdown("""
        <div class="metric-card">
            <div class="metric-value">4</div>
            <div class="metric-label">Modèles disponibles</div>
        </div>
    """, unsafe_allow_html=True)

# --- INFO ---
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("A propos du pipeline PARTIE B"):
    st.markdown("""
    ### Pipeline de traitement (PARTIE B - Split Stratifié)
    
    Ce projet utilise le pipeline **PARTIE B** du notebook pour éviter le surapprentissage:
    
    1. **Split Stratifié** (80% train / 20% test) avec `stratify=y`
       - Maintient les proportions de classes dans train et test
       
    2. **Imputation** des valeurs manquantes (médiane)
    
    3. **Log-transform** + **StandardScaler**
       - Normalisation des features
       
    4. **Ajout de bruit** (sur le train uniquement):
       - Bruit gaussien (σ = 0.5)
       - Bruit multiplicatif (50%)
       - Random dropout (30%)
       
    5. **SMOTE** pour équilibrer les classes
       - Génère des exemples synthétiques de la classe minoritaire
    
    **Résultats attendus:**
    | Modèle | F1-Score |
    |---|---|
    | XGBoost | ~96% |
    | Random Forest | ~95% |
    | SVM | ~93% |
    | Decision Tree | ~91% |
    """)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("""
        <div class="sidebar-brand">
            <i class="fa-solid fa-shield-halved"></i>
            <span>IIoT Security</span>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(f"""
        <div class="sidebar-stat">
            <span class="sidebar-stat-label">Predictions</span>
            <span class="sidebar-stat-value">{st.session_state.total_predictions}</span>
        </div>
        <div class="sidebar-stat">
            <span class="sidebar-stat-label">Attacks</span>
            <span class="sidebar-stat-value">{st.session_state.total_attacks}</span>
        </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.total_predictions > 0:
        rate = (st.session_state.total_attacks / st.session_state.total_predictions) * 100
        st.markdown(f"""
            <div class="sidebar-stat">
                <span class="sidebar-stat-label">Threat Rate</span>
                <span class="sidebar-stat-value">{rate:.1f}%</span>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown(f'<p style="color: var(--text-muted); font-size: 0.82rem;">Use the sidebar to navigate between pages.</p>', unsafe_allow_html=True)