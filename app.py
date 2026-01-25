"""
🛡️ IIoT Brute Force Detector - Main Entry Point
Groupe 5 - Master IA & Objets Connectés

Structure de l'application:
- app.py (ce fichier) - Point d'entrée
- utils.py - Fonctions utilitaires partagées
- pages/
    - 1_🏠_Accueil.py - Page d'accueil
    - 2_📊_Tableau_de_bord.py - Dashboard
    - 3_🔍_Prediction.py - Prédiction avec PARTIE B
    - 4_🔴_Temps_Reel.py - Simulation temps réel
"""

import streamlit as st

# Redirection vers la page d'accueil
st.set_page_config(
    page_title="IIoT Brute Force Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import des utilitaires
from utils import apply_custom_css, init_session_state

# Initialisation
apply_custom_css()
init_session_state()

# --- HEADER ---
st.markdown("""
    <div style="text-align: center; padding: 20px 0 40px 0;">
        <h1 style="font-family: 'Orbitron', sans-serif; font-size: 3rem; margin: 0; color: #00FF99;">
            🛡️ IIoT Brute Force Detector
        </h1>
        <p style="color: #888; margin-top: 10px; font-size: 1.2rem;">
            Groupe 5 - Master IA & Objets Connectés
        </p>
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

# --- NAVIGATION CARDS ---
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("🧭 Navigation")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🏠</div>
            <div class="feature-title">Accueil</div>
            <div class="feature-desc">Page d'accueil et présentation du projet</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/1_🏠_Accueil.py", label="Aller à l'Accueil", icon="🏠")

with col2:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Tableau de bord</div>
            <div class="feature-desc">Statistiques et visualisations</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/2_📊_Tableau_de_bord.py", label="Voir le Dashboard", icon="📊")

with col3:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🔍</div>
            <div class="feature-title">Prédiction</div>
            <div class="feature-desc">Analyse avec PARTIE B (SMOTE + Bruit)</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/3_🔍_Prediction.py", label="Faire une Prédiction", icon="🔍")

with col4:
    st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🔴</div>
            <div class="feature-title">Temps Réel</div>
            <div class="feature-desc">Simulation de détection live</div>
        </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/4_🔴_Temps_Reel.py", label="Simulation Live", icon="🔴")

# --- STATS ---
st.markdown("<br><br>", unsafe_allow_html=True)
st.subheader("📈 Statistiques Globales")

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
with st.expander("ℹ️ À propos du pipeline PARTIE B"):
    st.markdown("""
    ### 🔬 Pipeline de traitement utilisé (PARTIE B - Split Stratifié)
    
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
    - XGBoost: ~96% F1-Score
    - Random Forest: ~95% F1-Score
    - SVM: ~93% F1-Score
    - Decision Tree: ~91% F1-Score
    """)

# --- SIDEBAR INFO ---
with st.sidebar:
    st.markdown("### 🛡️ IIoT Security")
    st.markdown("---")
    st.markdown(f"**Prédictions:** {st.session_state.total_predictions}")
    st.markdown(f"**Attaques:** {st.session_state.total_attacks}")
    
    if st.session_state.total_predictions > 0:
        rate = (st.session_state.total_attacks / st.session_state.total_predictions) * 100
        st.markdown(f"**Taux:** {rate:.1f}%")
    
    st.markdown("---")
    st.markdown("👈 Utilisez le menu pour naviguer")