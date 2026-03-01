"""
Tableau de bord - Dashboard view
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def render():
    """Render the Tableau de bord page content."""

    # --- PAGE TITLE ---
    st.markdown("""
        <div class="page-header">
            <div class="page-header-title">
                <i class="fa-solid fa-chart-line"></i> Tableau de bord
            </div>
            <p class="page-header-sub">Analyse de sécurité et métriques en temps réel</p>
        </div>
        <hr class="page-divider"/>
    """, unsafe_allow_html=True)

    # --- KPIs ROW ---
    col1, col2, col3, col4 = st.columns(4)

    attack_rate = (st.session_state.total_attacks / max(st.session_state.total_predictions, 1)) * 100
    normal_count = st.session_state.total_predictions - st.session_state.total_attacks

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{st.session_state.total_predictions}</div>
                <div class="metric-label">Mes Prédictions</div>
                <div class="metric-delta">Aujourd'hui</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{attack_rate:.1f}%</div>
                <div class="metric-label">Taux d'Attaques</div>
                <div class="metric-delta">{st.session_state.total_attacks} détectées</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-value">~96%</div>
                <div class="metric-label">Précision Modèle</div>
                <div class="metric-delta">XGBoost (PARTIE B)</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{normal_count}</div>
                <div class="metric-label">Trafic Normal</div>
                <div class="metric-delta">{normal_count}/{st.session_state.total_predictions}</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- CHARTS ROW ---
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-title"><i class="fa-solid fa-chart-area"></i> Tendance des prédictions</div>', unsafe_allow_html=True)
        
        if st.session_state.predictions_history:
            df_history = pd.DataFrame(st.session_state.predictions_history)
            df_history['date'] = pd.to_datetime(df_history['timestamp'])
            daily_stats = df_history.groupby(df_history['date'].dt.date).agg({
                'is_attack': ['sum', 'count']
            }).reset_index()
            daily_stats.columns = ['Date', 'Attaques', 'Total']
            daily_stats['Normal'] = daily_stats['Total'] - daily_stats['Attaques']
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=daily_stats['Date'], 
                y=daily_stats['Attaques'],
                mode='lines+markers', 
                name='Attaques',
                line=dict(color='#FF3B5C', width=2),
                marker=dict(size=8)
            ))
            fig.add_trace(go.Scatter(
                x=daily_stats['Date'], 
                y=daily_stats['Normal'],
                mode='lines+markers', 
                name='Normal',
                line=dict(color='#00E6B4', width=2),
                marker=dict(size=8)
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#7A8599", family="Inter"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                xaxis_title="Date",
                yaxis_title="Nombre",
                xaxis=dict(gridcolor="rgba(0,230,180,0.05)"),
                yaxis=dict(gridcolor="rgba(0,230,180,0.05)")
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucune donnée disponible. Effectuez des prédictions pour voir les tendances.")

    with col_right:
        st.markdown('<div class="section-title"><i class="fa-solid fa-chart-pie"></i> Répartition des résultats</div>', unsafe_allow_html=True)
        
        if st.session_state.total_predictions > 0:
            normal = st.session_state.total_predictions - st.session_state.total_attacks
            attack = st.session_state.total_attacks
            
            fig = go.Figure(data=[go.Pie(
                labels=['Normal', 'Brute Force'],
                values=[normal, attack],
                hole=0.45,
                marker_colors=['#00E6B4', '#FF3B5C'],
                textinfo='percent+label',
                textfont=dict(color='white', size=13, family="Inter")
            )])
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#7A8599", family="Inter"),
                showlegend=True,
                legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="right", x=1.3, font=dict(color="#E8ECF1")),
                title=dict(text=f"Total: {st.session_state.total_predictions} prédictions", font=dict(color="#7A8599", size=13))
            )
            st.plotly_chart(fig, use_container_width=True)
            
            normal_pct = (normal / st.session_state.total_predictions) * 100
            st.markdown(f"""
                <div class="alert-success">
                    <i class="fa-solid fa-circle-check"></i> Trafic Normal (Global) &mdash; {normal} ({normal_pct:.1f}%)
                </div>
            """, unsafe_allow_html=True)
            
            if attack > 0:
                attack_pct = (attack / st.session_state.total_predictions) * 100
                st.markdown(f"""
                    <div class="alert-danger">
                        <i class="fa-solid fa-triangle-exclamation"></i> Attaques Détectées (Global) &mdash; {attack} ({attack_pct:.1f}%)
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Aucune donnée disponible. Effectuez des prédictions.")

    # --- HISTORIQUE ---
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title"><i class="fa-solid fa-clock-rotate-left"></i> Historique des prédictions récentes</div>', unsafe_allow_html=True)

    if st.session_state.predictions_history:
        df_recent = pd.DataFrame(st.session_state.predictions_history[-20:])
        df_recent['Status'] = df_recent['is_attack'].apply(lambda x: 'Brute Force' if x else 'Normal')
        df_recent['Probabilité'] = df_recent['probability'].apply(lambda x: f"{x:.2%}")
        df_recent['Date'] = pd.to_datetime(df_recent['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        st.dataframe(
            df_recent[['Date', 'Status', 'Probabilité']].iloc[::-1],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Aucun historique disponible. Allez sur la page Prédiction pour analyser des données.")

    # --- BOUTON RESET ---
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Réinitialiser les statistiques", type="secondary", use_container_width=True):
            st.session_state.predictions_history = []
            st.session_state.total_predictions = 0
            st.session_state.total_attacks = 0
            st.rerun()
