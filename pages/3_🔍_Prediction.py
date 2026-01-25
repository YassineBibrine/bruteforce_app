"""
🔍 Prédiction - Page de prédiction utilisant PARTIE B (Split Stratifié + SMOTE + Bruit)
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import sys
import os

# Ajouter le dossier parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    apply_custom_css, 
    init_session_state, 
    FEATURE_COLUMNS,
    load_or_train_model,
    preprocess_data_partie_b,
    get_model_prediction,
    plot_confusion_matrix,
    plot_precision_recall_curve
)

# Configuration de la page
st.set_page_config(
    page_title="Prédiction - IIoT Brute Force Detector",
    page_icon="🔍",
    layout="wide"
)

# Initialisation
apply_custom_css()
init_session_state()

# --- HEADER ---
st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1 style="font-family: 'Orbitron', sans-serif; font-size: 2rem; margin: 0;">
            🔍 Prédiction de Brute Force
        </h1>
        <p style="color: #888; margin-top: 5px;">PARTIE B - Split Stratifié avec SMOTE et Bruit</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- MODEL & UPLOAD SECTION ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📁 Uploader un fichier CSV")

with col2:
    model_choice = st.selectbox(
        "Modèle IA",
        ["XGBoost", "Random Forest", "SVM", "Decision Tree"],
        key="model_select",
        help="XGBoost offre les meilleures performances (~96% F1)"
    )

# Upload Area
uploaded_file = st.file_uploader(
    "Glissez-déposez votre fichier ici",
    type=['csv'],
    help="Limite: 200MB par fichier • CSV avec colonnes requises",
    key="file_uploader"
)

if uploaded_file is None:
    st.warning("⚠️ Veuillez uploader un fichier CSV pour commencer la prédiction.")
    
    # Format attendu
    with st.expander("📋 Format attendu du fichier CSV"):
        st.markdown("Le fichier CSV doit contenir les **15 colonnes** suivantes:")
        cols = st.columns(3)
        for i, col in enumerate(FEATURE_COLUMNS):
            cols[i % 3].code(col)
        st.markdown("**+ colonne cible (obligatoire):** `is_bruteforce` (0 = Normal, 1 = Attaque)")
        
        st.markdown("---")
        st.markdown("""
        ### 🔬 Pipeline PARTIE B utilisé:
        1. **Split Stratifié** (80% train / 20% test) avec `stratify=y`
        2. **Imputation** des valeurs manquantes (médiane)
        3. **Log-transform** + **StandardScaler**
        4. **Ajout de bruit** (gaussien σ=0.5 + multiplicatif 50% + dropout 30%)
        5. **SMOTE** pour équilibrer les classes
        """)

else:
    # Load data
    df = pd.read_csv(uploaded_file)
    
    # Validate columns
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        st.error(f"❌ Colonnes manquantes: {missing_cols}")
        st.stop()
    
    if 'is_bruteforce' not in df.columns:
        st.error("❌ La colonne `is_bruteforce` est obligatoire pour l'entraînement")
        st.stop()
    
    st.success(f"✅ Fichier chargé: {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    
    # Show class distribution
    col1, col2 = st.columns(2)
    with col1:
        class_dist = df['is_bruteforce'].value_counts()
        st.info(f"📊 Distribution: {class_dist[0]:,} Normal (0) | {class_dist[1]:,} Brute Force (1)")
    
    with col2:
        threshold = st.slider("Seuil de détection", 0.1, 0.9, 0.5, 0.05)
    
    # Predict button
    if st.button("🚀 Lancer la Prédiction (PARTIE B)", type="primary", use_container_width=True):
        
        with st.spinner("🔄 Prétraitement PARTIE B en cours..."):
            
            # Préparation des données
            X = df[FEATURE_COLUMNS]
            y = df['is_bruteforce']
            
            # ========================================
            # PARTIE B: SPLIT STRATIFIÉ
            # ========================================
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=0.2,
                stratify=y,  # IMPORTANT: maintient les proportions
                random_state=42,
                shuffle=True
            )
            
            st.write(f"📊 Split stratifié: Train={len(X_train):,} | Test={len(X_test):,}")
            
            # ========================================
            # PREPROCESSING TRAIN (avec bruit + SMOTE)
            # ========================================
            X_train_processed, y_train_resampled, imputer, scaler = preprocess_data_partie_b(
                pd.DataFrame(X_train.values, columns=FEATURE_COLUMNS),
                y=y_train,
                is_training=True,
                add_noise=True  # Ajout du bruit PARTIE B
            )
            
            st.write(f"⚖️ Après SMOTE: {len(X_train_processed):,} échantillons")
            
            # ========================================
            # PREPROCESSING TEST (sans bruit, sans SMOTE)
            # ========================================
            X_test_processed, _, _ = preprocess_data_partie_b(
                pd.DataFrame(X_test.values, columns=FEATURE_COLUMNS),
                is_training=False,
                imputer=imputer,
                scaler=scaler,
                add_noise=False
            )
            
            # Sauvegarder dans session state
            st.session_state.imputer = imputer
            st.session_state.scaler = scaler
        
        with st.spinner(f"🤖 Entraînement du modèle {model_choice}..."):
            # Entraînement
            model = load_or_train_model(model_choice, X_train_processed, y_train_resampled)
            st.session_state.model = model
        
        with st.spinner("📊 Génération des prédictions..."):
            # Prédictions
            y_pred, y_proba = get_model_prediction(model, X_test_processed, threshold)
            
            # Update stats
            st.session_state.total_predictions += len(y_pred)
            st.session_state.total_attacks += int(y_pred.sum())
            
            # Add to history
            for i in range(len(y_pred)):
                st.session_state.predictions_history.append({
                    'timestamp': datetime.now(),
                    'is_attack': int(y_pred[i]),
                    'probability': float(y_proba[i])
                })
        
        # ========================================
        # RÉSULTATS
        # ========================================
        st.markdown("---")
        st.subheader("📊 Résultats de la Prédiction (PARTIE B)")
        
        # KPIs
        col1, col2, col3, col4 = st.columns(4)
        
        accuracy = (y_pred == y_test.values).mean()
        
        col1.metric("📦 Total Analysé", f"{len(y_pred):,}")
        col2.metric("🚨 Attaques Détectées", f"{int(y_pred.sum()):,}")
        col3.metric("✅ Trafic Normal", f"{int((y_pred == 0).sum()):,}")
        col4.metric("🎯 Accuracy", f"{accuracy:.2%}")
        
        # Visualizations
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.subheader("🎯 Matrice de Confusion")
            fig_cm = plot_confusion_matrix(y_test, y_pred)
            st.plotly_chart(fig_cm, use_container_width=True)
        
        with col_right:
            st.subheader("📈 Courbe Precision-Recall")
            fig_pr = plot_precision_recall_curve(y_test, y_proba)
            st.plotly_chart(fig_pr, use_container_width=True)
        
        # Classification Report
        st.subheader("📋 Rapport de Classification")
        report = classification_report(y_test, y_pred, target_names=['Normal', 'Brute Force'], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
        
        # Analyse par seuil
        st.subheader("🎚️ Analyse des Seuils de Détection")
        from sklearn.metrics import f1_score, precision_score, recall_score
        
        results = []
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            y_pred_t = (y_proba >= t).astype(int)
            results.append({
                'Seuil': t,
                'Precision': precision_score(y_test, y_pred_t, zero_division=0),
                'Recall': recall_score(y_test, y_pred_t),
                'F1-Score': f1_score(y_test, y_pred_t)
            })
        
        results_df = pd.DataFrame(results)
        st.dataframe(results_df.style.format("{:.3f}"), use_container_width=True)
        
        # Predictions table
        st.subheader("📋 Détail des Prédictions (échantillon)")
        
        # Créer un DataFrame avec les résultats
        results_detail = X_test.copy()
        results_detail['Réel'] = y_test.values
        results_detail['Prédit'] = y_pred
        results_detail['Prédiction'] = ['🚨 Brute Force' if p == 1 else '✅ Normal' for p in y_pred]
        results_detail['Probabilité'] = [f"{p:.2%}" for p in y_proba]
        results_detail['Correct'] = ['✅' if r == p else '❌' for r, p in zip(y_test.values, y_pred)]
        
        st.dataframe(
            results_detail[['Prédiction', 'Probabilité', 'Correct', 'Réel', 'Prédit'] + FEATURE_COLUMNS[:5]].head(50),
            use_container_width=True
        )
        
        # Message de succès
        st.success(f"✅ Prédiction terminée! Accuracy: {accuracy:.2%} | F1-Score (Brute Force): {report['Brute Force']['f1-score']:.3f}")
