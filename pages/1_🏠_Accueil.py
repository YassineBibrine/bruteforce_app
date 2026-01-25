"""
🏠 Accueil - Page d'accueil de l'application IIoT Brute Force Detector
"""

import streamlit as st
import sys
import os

# Ajouter le dossier parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import apply_custom_css, init_session_state

# Configuration de la page
st.set_page_config(
    page_title="Accueil - IIoT Brute Force Detector",
    page_icon="🏠",
    layout="wide"
)

# Initialisation
apply_custom_css()
init_session_state()

# --- HEADER ---
st.markdown("""
    <div style="text-align: center; padding: 10px 0 30px 0;">
        <h1 style="font-family: 'Orbitron', sans-serif; font-size: 2.5rem; margin: 0;">
            🛡️ IIoT Brute Force Detector
        </h1>
        <p style="color: #888; margin-top: 5px;">Groupe 5 - Master IA & Objets Connectés</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- WELCOME BOX ---
st.markdown("""
    <div class="welcome-box">
        <h1 class="welcome-title">Bienvenue sur IIoT Security Platform !</h1>
        <p class="welcome-subtitle">
            Découvrez notre plateforme d'analyse prédictive des attaques Brute Force.<br>
            Grâce à l'intelligence artificielle et au machine learning, anticipez les<br>
            comportements malveillants et optimisez la sécurité de vos réseaux IIoT.
        </p>
    </div>
""", unsafe_allow_html=True)

# --- FEATURE CARDS ---
st.markdown("<br>", unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <div class="feature-title">Analytics Avancés</div>
            <div class="feature-desc">Tableaux de bord interactifs et métriques en temps réel pour suivre l'état de sécurité</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <div class="feature-title">IA Prédictive</div>
            <div class="feature-desc">Modèles de machine learning (XGBoost, Random Forest, SVM) pour détecter les attaques</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">✅</div>
            <div class="feature-title">Fiabilité</div>
            <div class="feature-desc">Précision de 99% et validation croisée rigoureuse sur données réelles</div>
        </div>
    """, unsafe_allow_html=True)

# --- STATS ---
st.markdown("<br><br>", unsafe_allow_html=True)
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
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
    <div style="text-align: center; padding: 20px; color: #888;">
        Commencez dès maintenant en explorant le tableau de bord ou en testant nos prédictions
    </div>
""", unsafe_allow_html=True)

# --- INFO BOX ---
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("ℹ️ À propos du projet"):
    st.markdown("""
    ### 🔍 Détection d'attaques Brute Force dans les réseaux IIoT
    
    Ce projet utilise des techniques de **Machine Learning** pour détecter les attaques 
    Brute Force dans les environnements Industrial Internet of Things (IIoT).
    
    **Pipeline de traitement (PARTIE B - Split Stratifié):**
    1. 📥 **Ingestion:** Chargement des logs réseaux
    2. 🔧 **Prétraitement:** Imputation médiane, Log-transform, StandardScaler
    3. 🎲 **Augmentation:** Bruit gaussien + multiplicatif + dropout
    4. ⚖️ **Équilibrage:** SMOTE pour gérer le déséquilibre des classes
    5. 🤖 **Prédiction:** Classification Normal / Brute Force
    
    **Modèles disponibles:**
    - XGBoost (~96% F1-Score)
    - Random Forest (~95% F1-Score)
    - SVM (~93% F1-Score)
    - Decision Tree (~91% F1-Score)
    """)
