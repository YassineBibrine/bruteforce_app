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
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Roboto:wght@300;400;500&display=swap');
        
        .stApp {
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #0f0f23 100%);
            color: #FAFAFA;
        }
        
        /* Cards */
        .metric-card {
            background: linear-gradient(145deg, #1e1e30, #252540);
            border: 1px solid #00FF9933;
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0, 255, 153, 0.1);
        }
        
        .metric-value {
            font-size: 2.5rem;
            font-weight: bold;
            color: #00FF99;
            font-family: 'Orbitron', sans-serif;
        }
        
        .metric-label {
            font-size: 0.9rem;
            color: #888;
            margin-top: 5px;
        }
        
        .metric-delta {
            font-size: 0.8rem;
            color: #00FF99;
            margin-top: 5px;
        }
        
        /* Feature Cards */
        .feature-card {
            background: linear-gradient(145deg, #1e1e30, #252540);
            border: 1px solid #00FF9933;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        .feature-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(0, 255, 153, 0.2);
        }
        
        .feature-icon {
            font-size: 3rem;
            margin-bottom: 15px;
        }
        
        .feature-title {
            color: #00FF99;
            font-size: 1.2rem;
            font-weight: bold;
            margin-bottom: 10px;
        }
        
        .feature-desc {
            color: #888;
            font-size: 0.9rem;
        }
        
        /* Welcome Section */
        .welcome-box {
            background: linear-gradient(145deg, rgba(0, 255, 153, 0.1), rgba(0, 212, 170, 0.05));
            border: 1px solid #00FF9944;
            border-radius: 20px;
            padding: 40px;
            text-align: center;
            margin: 30px 0;
        }
        
        .welcome-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 2.5rem;
            color: #00FF99;
            margin-bottom: 20px;
        }
        
        .welcome-subtitle {
            color: #CCCCCC;
            font-size: 1.1rem;
            line-height: 1.8;
        }
        
        /* Section Headers */
        h1, h2, h3 {
            color: #00FF99;
            font-family: 'Orbitron', sans-serif;
        }
        
        /* Hide Streamlit elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Alert boxes */
        .alert-success {
            background: linear-gradient(145deg, rgba(0, 255, 153, 0.1), rgba(0, 255, 153, 0.05));
            border-left: 4px solid #00FF99;
            padding: 15px 20px;
            border-radius: 0 10px 10px 0;
        }
        
        .alert-danger {
            background: linear-gradient(145deg, rgba(255, 75, 75, 0.1), rgba(255, 75, 75, 0.05));
            border-left: 4px solid #FF4B4B;
            padding: 15px 20px;
            border-radius: 0 10px 10px 0;
        }
        </style>
    """, unsafe_allow_html=True)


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
        colorscale=[[0, '#1e1e30'], [0.5, '#00AA66'], [1, '#00FF99']],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20, "color": "white"},
        hoverongaps=False
    ))
    fig.update_layout(
        title="Matrice de Confusion",
        xaxis_title="Prédit",
        yaxis_title="Réel",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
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
        line=dict(color='#00FF99', width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 255, 153, 0.1)'
    ))
    fig.update_layout(
        title="Courbe Precision-Recall",
        xaxis_title="Recall",
        yaxis_title="Precision",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )
    return fig
