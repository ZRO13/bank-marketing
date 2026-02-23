import streamlit as st
import sys
import os


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PARENT_ROOT = os.path.dirname(PROJECT_ROOT)
sys.path.append(PARENT_ROOT)

main_page = st.Page(
    "pages/home.py",
    title="Inicio",
    icon="🏠"  # casa clara y universal
)

exploratory_analysis = st.Page(
    "pages/exploratory_analysis.py",
    title="Análisis Exploratorio",
    icon="🔍",  # lupa para exploración
    url_path="analisis-exploratorio"
)

model_metrics = st.Page(
    "pages/model_metrics.py",
    title="Métricas del Modelo",
    icon="📊",  # gráfico de barras
    url_path="metricas"
)

prediction_risk = st.Page(
    "pages/prediction_risk.py",
    title="Predicción de Riesgo",
    icon="⚠️",  # advertencia para riesgo
    url_path="prediccion"
)


pg = st.navigation([
    main_page,
    exploratory_analysis,
    model_metrics,
    prediction_risk
])

st.markdown("""
    <style>
    /* Cambiar color de botones activos */
    button[data-baseweb="button"] {
        background-color: #0072B2 !important;
        color: white !important;
        font-weight: 600;
        border-radius: 8px !important;
    }
    button[data-baseweb="button"]:hover {
        background-color: #005C99 !important;
        color: #fff !important;
    }
    </style>
""", unsafe_allow_html=True)

pg.run()