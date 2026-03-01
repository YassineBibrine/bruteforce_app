"""
Utilitaires partagés pour l'application IIoT Brute Force Detector
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, f1_score
from imblearn.over_sampling import SMOTE
import plotly.graph_objects as go

# --- CONSTANTES DU PROJET ---
FEATURE_COLUMNS = [
    'id.orig_p',
    'id.resp_p',
    'orig_bytes',
    'resp_bytes',
    'orig_ip_bytes',
    'resp_ip_bytes',
    'total_bytes',
    'bytes_ratio',
    'mean_total_bytes',
    'std_total_bytes',
    'total_pkts',
    'time_diff',
    'rolling_time_mean',
    'max_duration',
    'mqtt_count'
]

# --- CSS PERSONNALISÉ ---
def apply_custom_css():
    # Load external resources (fonts + icons) in a separate markdown call
    st.markdown(
        '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css"/>'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet"/>'
        '<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200" rel="stylesheet"/>',
        unsafe_allow_html=True
    )

    # Inject all custom CSS
    st.markdown("""<style>
        /* ========================================
           ROOT VARIABLES
           ======================================== */
        :root {
            --bg-primary: #06080D;
            --bg-secondary: #0C1017;
            --bg-card: #0F1319;
            --bg-card-hover: #141A22;
            --border-subtle: rgba(0, 230, 180, 0.08);
            --border-glow: rgba(0, 230, 180, 0.25);
            --accent-primary: #00E6B4;
            --accent-secondary: #00C9FF;
            --accent-danger: #FF3B5C;
            --accent-warning: #FFB020;
            --text-primary: #E8ECF1;
            --text-secondary: #7A8599;
            --text-muted: #4A5568;
            --glass-bg: rgba(12, 16, 23, 0.65);
            --glass-border: rgba(0, 230, 180, 0.12);
            --glow-sm: 0 0 15px rgba(0, 230, 180, 0.07);
            --glow-md: 0 0 30px rgba(0, 230, 180, 0.1);
            --glow-lg: 0 4px 40px rgba(0, 230, 180, 0.15);
            --radius-sm: 8px;
            --radius-md: 14px;
            --radius-lg: 20px;
            --radius-xl: 28px;
        }

        /* ========================================
           GLOBAL
           ======================================== */
        .stApp, [data-testid="stAppViewContainer"] {
            background: var(--bg-primary) !important;
            color: var(--text-primary);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        button[kind="headerNoPadding"] {
            display: none !important;
            visibility: hidden !important;
        }

        /* ========================================
           HIDE STREAMLIT DEFAULTS
           ======================================== */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] { 
            background: transparent !important;
            backdrop-filter: blur(10px);
        }
        [data-testid="stDeployButton"] { display: none !important; }
        .stDeployButton { display: none !important; }
        div[data-testid="stDecoration"] { display: none !important; }

        /* ========================================
           TYPOGRAPHY
           ======================================== */
        h1, h2, h3, h4, h5, h6,
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            font-family: 'Inter', sans-serif !important;
            color: var(--text-primary) !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }

        /* Scoped font: only custom classes and safe Streamlit text elements */
        .welcome-title, .welcome-subtitle,
        .page-header-title, .page-header-sub,
        .section-title, .feature-title, .feature-desc,
        .metric-value, .metric-label, .metric-delta,
        .sidebar-brand span, .sidebar-stat-label, .sidebar-stat-value,
        .alert-success, .alert-danger {
            font-family: 'Inter', sans-serif;
        }

        /* Restore Streamlit native icons where possible */
        span.material-symbols-rounded,
        span[data-baseweb="icon"] {
            font-family: 'Material Symbols Rounded' !important;
            -webkit-text-fill-color: initial !important;
        }

        /* ========================================
           HERO BANNER / WELCOME BOX
           ======================================== */
        .welcome-box {
            position: relative;
            background: linear-gradient(
                135deg,
                rgba(0, 230, 180, 0.06) 0%,
                rgba(0, 201, 255, 0.04) 50%,
                rgba(0, 230, 180, 0.02) 100%
            );
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-xl);
            padding: 55px 45px;
            text-align: center !important;
            margin: 20px 0 30px 0;
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            box-shadow:
                var(--glow-md),
                inset 0 1px 0 rgba(255, 255, 255, 0.04);
            overflow: hidden;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }

        .welcome-box::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 1px;
            background: linear-gradient(
                90deg,
                transparent 0%,
                var(--accent-primary) 50%,
                transparent 100%
            );
            opacity: 0.4;
        }

        .welcome-title {
            font-family: 'Inter', sans-serif !important;
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 16px;
            letter-spacing: -0.03em;
        }

        .welcome-subtitle {
            color: var(--text-secondary);
            font-size: 1.05rem;
            line-height: 1.9;
            font-weight: 400;
            max-width: 680px;
            margin: 0 auto !important;
            text-align: center !important;
            width: 100%;
        }

        /* ========================================
           METRIC CARDS
           ======================================== */
        .metric-card {
            position: relative;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            padding: 28px 24px;
            border-radius: var(--radius-lg);
            text-align: center;
            box-shadow: var(--glow-sm);
            transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
            overflow: hidden;
        }

        .metric-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2px;
            background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary));
            opacity: 0.6;
            border-radius: var(--radius-lg) var(--radius-lg) 0 0;
        }

        .metric-card:hover {
            border-color: var(--border-glow);
            box-shadow: var(--glow-lg);
            transform: translateY(-3px);
        }

        .metric-value {
            font-size: 2.4rem;
            font-weight: 800;
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-family: 'JetBrains Mono', monospace;
            letter-spacing: -0.02em;
        }

        .metric-label {
            font-size: 0.82rem;
            color: var(--text-secondary);
            margin-top: 8px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 500;
        }

        .metric-delta {
            font-size: 0.78rem;
            color: var(--accent-primary);
            margin-top: 6px;
            font-weight: 500;
        }

        /* ========================================
           NAV / FEATURE CARDS
           ======================================== */
        .feature-card {
            position: relative;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            padding: 32px 24px 28px;
            border-radius: var(--radius-lg);
            text-align: center;
            transition: all 0.35s cubic-bezier(0.25, 0.8, 0.25, 1);
            overflow: hidden;
            min-height: 200px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }

        .feature-card::after {
            content: '';
            position: absolute;
            bottom: 0; left: 20%; right: 20%;
            height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-primary), transparent);
            opacity: 0;
            transition: opacity 0.35s ease;
        }

        .feature-card:hover {
            transform: translateY(-6px);
            border-color: var(--border-glow);
            box-shadow: var(--glow-lg);
            background: var(--bg-card-hover);
        }

        .feature-card:hover::after {
            opacity: 0.7;
        }

        .feature-icon {
            width: 56px;
            height: 56px;
            border-radius: 16px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 18px;
            font-size: 1.5rem;
            background: linear-gradient(135deg, rgba(0,230,180,0.1), rgba(0,201,255,0.08));
            border: 1px solid rgba(0,230,180,0.15);
            color: var(--accent-primary);
        }

        .feature-icon i {
            font-size: 1.4rem;
        }

        .feature-title {
            color: var(--text-primary);
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 8px;
            letter-spacing: -0.01em;
        }

        .feature-desc {
            color: var(--text-secondary);
            font-size: 0.85rem;
            line-height: 1.5;
            font-weight: 400;
        }

        /* ========================================
           ALERT BOXES
           ======================================== */
        .alert-success {
            background: rgba(0, 230, 180, 0.06);
            border-left: 3px solid var(--accent-primary);
            padding: 16px 22px;
            border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
            color: var(--text-primary);
            font-size: 0.92rem;
        }

        .alert-danger {
            background: rgba(255, 59, 92, 0.06);
            border-left: 3px solid var(--accent-danger);
            padding: 16px 22px;
            border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
            color: var(--text-primary);
            font-size: 0.92rem;
        }

        /* ========================================
           PAGE HEADER
           ======================================== */
        .page-header {
            text-align: center;
            padding: 25px 0 15px;
        }

        .page-header-title {
            font-family: 'Inter', sans-serif;
            font-size: 2.6rem;
            font-weight: 800;
            background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0;
            letter-spacing: -0.03em;
            display: inline-flex;
            align-items: center;
            gap: 14px;
        }

        .page-header-title i {
            font-size: 2.2rem;
            -webkit-text-fill-color: var(--accent-primary);
        }

        .page-header-sub {
            color: var(--text-secondary);
            margin-top: 8px;
            font-size: 1rem;
            font-weight: 400;
        }

        .page-divider {
            border: none;
            height: 1px;
            background: linear-gradient(90deg, transparent, var(--border-glow), transparent);
            margin: 10px 0 25px;
        }

        /* ========================================
           SECTION TITLES
           ======================================== */
        .section-title {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            font-family: 'Inter', sans-serif;
            font-weight: 700;
            font-size: 1.15rem;
            color: var(--text-primary);
            margin: 20px 0 15px;
            letter-spacing: -0.01em;
        }

        .section-title i {
            color: var(--accent-primary);
            font-size: 1.1rem;
        }

        /* ========================================
           BUTTONS
           ======================================== */
        .stButton > button,
        button[kind="primary"] {
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary)) !important;
            color: #06080D !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: var(--radius-sm) !important;
            padding: 0.6rem 1.6rem !important;
            font-family: 'Inter', sans-serif !important;
            letter-spacing: 0.02em;
            transition: all 0.25s ease !important;
            box-shadow: 0 2px 12px rgba(0, 230, 180, 0.2) !important;
        }

        .stButton > button:hover,
        button[kind="primary"]:hover {
            box-shadow: 0 4px 24px rgba(0, 230, 180, 0.35) !important;
            transform: translateY(-1px);
        }

        /* Page links */
        [data-testid="stPageLink"] a {
            background: transparent !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-sm) !important;
            color: var(--text-secondary) !important;
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            transition: all 0.25s ease !important;
        }

        [data-testid="stPageLink"] a:hover {
            border-color: var(--accent-primary) !important;
            color: var(--accent-primary) !important;
            background: rgba(0, 230, 180, 0.04) !important;
        }

        /* ========================================
           INPUTS & WIDGETS
           ======================================== */
        .stSelectbox > div > div,
        .stSlider > div,
        .stFileUploader > div {
            font-family: 'Inter', sans-serif !important;
        }

        [data-testid="stFileUploader"] > div {
            border: 1px dashed var(--border-glow) !important;
            border-radius: var(--radius-md) !important;
            background: var(--bg-card) !important;
        }

        /* ========================================
           EXPANDER
           ======================================== */
        [data-testid="stExpander"] {
            background: var(--bg-card) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
        }

        /* Style the expander summary text */
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary > span > span:last-child {
            font-family: 'Inter', sans-serif !important;
            font-weight: 600 !important;
            color: var(--text-primary) !important;
        }

        /* Hide the broken native Material icon completely */
        [data-testid="stExpanderToggleIcon"] {
            visibility: hidden !important;
            position: relative;
            width: 1.2rem;
            height: 1.2rem;
        }

        /* Replace with a FontAwesome chevron */
        [data-testid="stExpanderToggleIcon"]::before {
            visibility: visible;
            font-family: 'Font Awesome 6 Free' !important;
            font-weight: 900;
            content: '\f078';  /* fa-chevron-down */
            color: var(--accent-primary);
            font-size: 0.85rem;
            position: absolute;
            left: 0;
            top: 50%;
            transform: translateY(-50%);
            transition: transform 0.3s ease;
        }

        /* Rotate chevron when expanded */
        [data-testid="stExpander"][open] [data-testid="stExpanderToggleIcon"]::before {
            transform: translateY(-50%) rotate(180deg);
        }

        /* ========================================
           DATAFRAME
           ======================================== */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            overflow: hidden;
        }

        /* ========================================
           SIDEBAR CUSTOM
           ======================================== */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 5px 0;
        }

        .sidebar-brand i {
            font-size: 1.3rem;
            color: var(--accent-primary);
        }

        .sidebar-brand span {
            font-size: 1.1rem;
            font-weight: 700;
            color: var(--text-primary);
        }

        .sidebar-stat {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid var(--border-subtle);
        }

        .sidebar-stat-label {
            color: var(--text-secondary);
            font-size: 0.85rem;
            font-weight: 500;
        }

        .sidebar-stat-value {
            color: var(--accent-primary);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.95rem;
        }

        /* ========================================
           MISC / STREAMLIT OVERRIDES
           ======================================== */
        hr {
            border-color: var(--border-subtle) !important;
        }

        .stProgress > div > div > div {
            background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary)) !important;
        }

        [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace !important;
            color: var(--accent-primary) !important;
        }

        [data-testid="stMetricLabel"] {
            font-family: 'Inter', sans-serif !important;
            color: var(--text-secondary) !important;
        }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: var(--bg-primary); }
        ::-webkit-scrollbar-thumb {
            background: var(--border-glow);
            border-radius: 3px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: var(--accent-primary);
        }
</style>""", unsafe_allow_html=True)


# --- SESSION STATE INITIALIZATION ---
def init_session_state():
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    if 'total_predictions' not in st.session_state:
        st.session_state.total_predictions = 0
    if 'total_attacks' not in st.session_state:
        st.session_state.total_attacks = 0
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'imputer' not in st.session_state:
        st.session_state.imputer = None
    if 'scaler' not in st.session_state:
        st.session_state.scaler = None


# --- FONCTIONS DE MODÉLISATION ---
def load_or_train_model(model_name, X_train, y_train):
    """Charge ou entraîne un modèle selon le choix de l'utilisateur."""
    if model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(
            max_depth=15,
            class_weight='balanced',
            random_state=42
        )
    elif model_name == "SVM":
        model = SVC(
            kernel='rbf',
            class_weight='balanced',
            probability=True,
            random_state=42
        )
    else:  # XGBoost
        try:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        except ImportError:
            st.warning("XGBoost non installé, utilisation de Random Forest par défaut")
            model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
    
    model.fit(X_train, y_train)
    return model


def preprocess_data_partie_b(df, y=None, is_training=True, imputer=None, scaler=None, add_noise=True):
    """
    Applique le pipeline de prétraitement PARTIE B:
    - Imputation des valeurs manquantes
    - Log-transform
    - Scaling
    - Ajout de bruit (train uniquement)
    - SMOTE (train uniquement)
    """
    X = df[FEATURE_COLUMNS].copy()
    
    # 1. Imputation des valeurs manquantes
    if is_training:
        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X)
    else:
        X_imp = imputer.transform(X)
    
    # 2. Log-transform
    X_log = np.log1p(X_imp)
    
    # 3. Scaling
    if is_training:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_log)
    else:
        X_scaled = scaler.transform(X_log)
    
    # 4. Ajout de bruit FORT (PARTIE B) - uniquement pour le training
    if is_training and add_noise:
        np.random.seed(42)
        
        # Bruit gaussien très fort
        noise_std = 0.5
        X_scaled = X_scaled + np.random.normal(0, noise_std, X_scaled.shape)
        
        # Bruit multiplicatif
        noise_factor = 0.5
        X_scaled = X_scaled * (1 + noise_factor * np.random.randn(*X_scaled.shape))
        
        # Random feature dropout (30% des valeurs remplacées par 0)
        drop_prob = 0.3
        mask = np.random.binomial(1, 1 - drop_prob, X_scaled.shape)
        X_scaled = X_scaled * mask
    
    # 5. SMOTE (uniquement pour le training)
    if is_training and y is not None:
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
        return X_resampled, y_resampled, imputer, scaler
    
    return X_scaled, imputer, scaler


def get_model_prediction(model, X_scaled, threshold=0.5):
    """Obtient les prédictions du modèle avec un seuil personnalisable."""
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_scaled)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        return y_pred, y_proba
    else:
        y_pred = model.predict(X_scaled)
        return y_pred, y_pred.astype(float)


# --- FONCTIONS DE VISUALISATION ---
def plot_confusion_matrix(y_true, y_pred):
    """Crée une matrice de confusion interactive."""
    cm = confusion_matrix(y_true, y_pred)
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Normal', 'Brute Force'],
        y=['Normal', 'Brute Force'],
        colorscale=[[0, '#0C1017'], [0.5, '#007A5E'], [1, '#00E6B4']],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20, "color": "white", "family": "Inter"},
        hoverongaps=False
    ))
    fig.update_layout(
        title=dict(text="Matrice de Confusion", font=dict(color="#E8ECF1", family="Inter", size=14)),
        xaxis_title="Prédit",
        yaxis_title="Réel",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#7A8599", family="Inter")
    )
    return fig


def plot_precision_recall_curve(y_true, y_proba):
    """Crée une courbe Precision-Recall interactive."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recalls, y=precisions,
        mode='lines',
        name='PR Curve',
        line=dict(color='#00E6B4', width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 230, 180, 0.08)'
    ))
    fig.update_layout(
        title=dict(text="Courbe Precision-Recall", font=dict(color="#E8ECF1", family="Inter", size=14)),
        xaxis_title="Recall",
        yaxis_title="Precision",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#7A8599", family="Inter"),
        xaxis=dict(gridcolor="rgba(0,230,180,0.05)"),
        yaxis=dict(gridcolor="rgba(0,230,180,0.05)")
    )
    return fig
