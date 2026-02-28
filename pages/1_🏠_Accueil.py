"""
Accueil - Page d'accueil de l'application IIoT Brute Force Detector
"""

import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import apply_custom_css, init_session_state

st.set_page_config(
    page_title="Accueil - IIoT Brute Force Detector",
    page_icon="🛡️",
    layout="wide"
)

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

# --- FEATURE CARDS ---
st.markdown("<br>", unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-chart-mixed"></i></div>
            <div class="feature-title">Analytics Avancés</div>
            <div class="feature-desc">Tableaux de bord interactifs et métriques en temps réel pour suivre l'état de sécurité</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-brain"></i></div>
            <div class="feature-title">IA Prédictive</div>
            <div class="feature-desc">Modèles de machine learning (XGBoost, Random Forest, SVM) pour détecter les attaques</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-circle-check"></i></div>
            <div class="feature-title">Fiabilité</div>
            <div class="feature-desc">Précision de 99% et validation croisée rigoureuse sur données réelles</div>
        </div>
    """, unsafe_allow_html=True)

# --- STATS ---
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-title"><i class="fa-solid fa-chart-bar"></i> Statistiques</div>', unsafe_allow_html=True)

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

# --- CALL TO ACTION ---
st.markdown("""
    <div style="text-align: center; padding: 30px 0 10px; color: var(--text-muted); font-size: 0.95rem;">
        Commencez par explorer le tableau de bord ou testez une prédiction.
    </div>
""", unsafe_allow_html=True)

# --- INFO BOX ---
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("A propos du projet"):
    st.markdown("""
    ### Détection d'attaques Brute Force dans les réseaux IIoT
    
    Ce projet utilise des techniques de **Machine Learning** pour détecter les attaques 
    Brute Force dans les environnements Industrial Internet of Things (IIoT).
    
    **Pipeline de traitement (PARTIE B - Split Stratifié):**
    1. **Ingestion:** Chargement des logs réseaux
    2. **Prétraitement:** Imputation médiane, Log-transform, StandardScaler
    3. **Augmentation:** Bruit gaussien + multiplicatif + dropout
    4. **Equilibrage:** SMOTE pour gérer le déséquilibre des classes
    5. **Prédiction:** Classification Normal / Brute Force
    
    **Modèles disponibles:**
    | Modèle | F1-Score |
    |---|---|
    | XGBoost | ~96% |
    | Random Forest | ~95% |
    | SVM | ~93% |
    | Decision Tree | ~91% |
    """)
