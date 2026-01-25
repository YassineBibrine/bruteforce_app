"""
🔴 Temps Réel - Simulation de détection en temps réel
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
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
    get_model_prediction
)

# Configuration de la page
st.set_page_config(
    page_title="Temps Réel - IIoT Brute Force Detector",
    page_icon="🔴",
    layout="wide"
)

# Initialisation
apply_custom_css()
init_session_state()

# --- HEADER ---
st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1 style="font-family: 'Orbitron', sans-serif; font-size: 2rem; margin: 0;">
            🔴 Détection en Temps Réel
        </h1>
        <p style="color: #888; margin-top: 5px;">Simulation de détection paquet par paquet</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- CONFIGURATION ---
col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader(
        "📁 Charger les données de test (CSV)",
        type=['csv'],
        key="realtime_upload"
    )

with col2:
    model_choice = st.selectbox(
        "🤖 Modèle", 
        ["XGBoost", "Random Forest", "SVM", "Decision Tree"], 
        key="rt_model"
    )
    speed = st.slider("⏱️ Vitesse (sec)", 0.1, 2.0, 0.3, 0.1)
    threshold = st.slider("🎯 Seuil", 0.1, 0.9, 0.5, 0.05, key="rt_threshold")
    n_samples_limit = st.slider("📊 Nombre de paquets", 20, 200, 50, 10)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    # Validation
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        st.error(f"❌ Colonnes manquantes: {missing_cols}")
        st.stop()
    
    has_labels = 'is_bruteforce' in df.columns
    
    if not has_labels:
        st.error("❌ La colonne `is_bruteforce` est nécessaire pour la simulation")
        st.stop()
    
    st.success(f"✅ Fichier chargé: {df.shape[0]:,} lignes")
    
    # --- BOUTON DÉMARRER ---
    if st.button("▶️ Démarrer la Simulation", type="primary", use_container_width=True):
        
        # Préparation des données
        X = df[FEATURE_COLUMNS]
        y = df['is_bruteforce']
        
        # Split stratifié PARTIE B
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            stratify=y,
            random_state=42,
            shuffle=True
        )
        
        # Preprocessing TRAIN avec bruit + SMOTE
        with st.spinner("🔄 Préparation du modèle (PARTIE B)..."):
            X_train_processed, y_train_resampled, imputer, scaler = preprocess_data_partie_b(
                pd.DataFrame(X_train.values, columns=FEATURE_COLUMNS),
                y=y_train,
                is_training=True,
                add_noise=True
            )
            
            # Entraînement
            model = load_or_train_model(model_choice, X_train_processed, y_train_resampled)
        
        st.success(f"✅ Modèle {model_choice} prêt!")
        
        # --- PLACEHOLDERS ---
        metrics_placeholder = st.empty()
        alert_placeholder = st.empty()
        chart_placeholder = st.empty()
        table_placeholder = st.empty()
        
        detect_history = []
        progress_bar = st.progress(0)
        
        n_samples = min(n_samples_limit, len(X_test))
        
        # --- SIMULATION ---
        for i in range(n_samples):
            # Extraire une ligne
            row_data = X_test.iloc[i:i+1]
            
            # Preprocessing TEST (sans bruit)
            row_processed, _, _ = preprocess_data_partie_b(
                pd.DataFrame(row_data.values, columns=FEATURE_COLUMNS),
                is_training=False,
                imputer=imputer,
                scaler=scaler,
                add_noise=False
            )
            
            # Prédiction
            pred, proba = get_model_prediction(model, row_processed, threshold)
            is_attack = pred[0]
            confidence = proba[0]
            real_label = y_test.iloc[i]
            
            # Historique
            detect_history.append({
                'Index': i + 1,
                'Probabilité': round(confidence, 3),
                'Prédit': 'Brute Force' if is_attack else 'Normal',
                'Réel': 'Brute Force' if real_label else 'Normal',
                'Correct': '✅' if is_attack == real_label else '❌',
                'Is_Attack': is_attack
            })
            
            df_history = pd.DataFrame(detect_history)
            
            # Calculs
            total_attacks = df_history['Is_Attack'].sum()
            total_traffic = len(df_history)
            pct_risk = round((total_attacks / total_traffic) * 100, 1) if total_traffic > 0 else 0
            correct_count = (df_history['Correct'] == '✅').sum()
            accuracy_live = round((correct_count / total_traffic) * 100, 1) if total_traffic > 0 else 0
            
            # --- METRICS ---
            with metrics_placeholder.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("📦 Analysés", total_traffic)
                k2.metric("🚨 Attaques", int(total_attacks))
                k3.metric("⚠️ Menace", f"{pct_risk}%")
                k4.metric("🎯 Précision", f"{accuracy_live}%")
            
            # --- ALERTE ---
            if is_attack:
                alert_placeholder.error(
                    f"🚨 ALERTE: Attaque Brute Force détectée ! (Confiance: {confidence:.1%})"
                )
            else:
                alert_placeholder.success("✅ Réseau Sécurisé - Analyse en cours...")
            
            # --- GRAPHIQUE ---
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_history['Index'], 
                y=df_history['Is_Attack'],
                mode='lines',
                fill='tozeroy',
                line=dict(color='#FF4B4B', width=2),
                fillcolor='rgba(255, 75, 75, 0.3)',
                name='Attaques'
            ))
            fig.update_layout(
                title="Flux d'Attaques en Temps Réel",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white",
                xaxis_title="Paquet",
                yaxis_title="Attaque détectée",
                yaxis=dict(tickmode='array', tickvals=[0, 1], ticktext=['Normal', 'Attaque'])
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            # --- TABLE ---
            table_placeholder.dataframe(
                df_history.tail(10)[['Index', 'Probabilité', 'Prédit', 'Réel', 'Correct']],
                use_container_width=True,
                hide_index=True
            )
            
            # Progress
            progress_bar.progress((i + 1) / n_samples)
            time.sleep(speed)
        
        # --- FIN DE SIMULATION ---
        progress_bar.empty()
        
        # Update session state
        st.session_state.total_predictions += len(detect_history)
        st.session_state.total_attacks += int(df_history['Is_Attack'].sum())
        
        # Add to history
        for h in detect_history:
            st.session_state.predictions_history.append({
                'timestamp': datetime.now(),
                'is_attack': h['Is_Attack'],
                'probability': h['Probabilité']
            })
        
        st.balloons()
        st.success(f"✅ Simulation terminée! {n_samples} paquets analysés | Précision: {accuracy_live}%")
        
        # --- JOURNAL DES INTRUSIONS ---
        st.subheader("📋 Journal des Intrusions Détectées")
        attacks_df = df_history[df_history['Prédit'] == 'Brute Force']
        
        if len(attacks_df) > 0:
            st.dataframe(attacks_df, use_container_width=True, hide_index=True)
            st.warning(f"⚠️ {len(attacks_df)} attaques Brute Force détectées sur {n_samples} paquets")
        else:
            st.success("✅ Aucune attaque détectée!")
        
        # Stats finales
        st.markdown("---")
        st.subheader("📊 Statistiques de la simulation")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{n_samples}</div>
                    <div class="metric-label">Paquets analysés</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{accuracy_live}%</div>
                    <div class="metric-label">Précision finale</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{int(total_attacks)}</div>
                    <div class="metric-label">Attaques détectées</div>
                </div>
            """, unsafe_allow_html=True)

else:
    st.info("👆 Chargez un fichier CSV pour démarrer la simulation en temps réel")
    
    with st.expander("ℹ️ Comment fonctionne la simulation ?"):
        st.markdown("""
        ### 🔴 Mode Temps Réel
        
        Ce mode simule l'analyse de paquets réseau en temps réel:
        
        1. **Chargement** d'un fichier CSV avec les données de test
        2. **Entraînement** du modèle choisi avec PARTIE B (SMOTE + bruit)
        3. **Simulation** paquet par paquet avec affichage en temps réel
        4. **Alertes** visuelles pour chaque attaque détectée
        
        **Paramètres ajustables:**
        - 🤖 Modèle: XGBoost, Random Forest, SVM, Decision Tree
        - ⏱️ Vitesse: délai entre chaque paquet
        - 🎯 Seuil: probabilité minimale pour classifier comme attaque
        - 📊 Nombre de paquets: limite de la simulation
        """)
