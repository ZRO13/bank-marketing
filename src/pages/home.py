import streamlit as st

st.markdown("""
    <h1 style="text-align: center;">
        SmartBank – Minería de Datos
    </h1>
""", unsafe_allow_html=True)

st.text(
    "Las instituciones financieras enfrentan el desafío de optimizar sus "
    "campañas de marketing para incrementar la aceptación de productos "
    "financieros. Analizar el comportamiento de los clientes permite "
    "identificar patrones clave que influyen en la toma de decisiones "
    "y mejorar la efectividad de las estrategias comerciales."
)

st.text(
    "En este proyecto se analizan datos históricos de campañas bancarias "
    "con el objetivo de evaluar el comportamiento de los clientes ante "
    "la oferta de inversiones a plazo fijo, identificando los factores "
    "más influyentes en la aceptación del producto."
)

st.header("Objetivo general")
st.text(
    "Desarrollar un modelo predictivo basado en técnicas de minería de datos "
    "que permita identificar clientes con mayor probabilidad de aceptar "
    "productos financieros, facilitando la toma de decisiones estratégicas "
    "y la optimización de campañas de marketing bancario mediante una "
    "interfaz gráfica interactiva."
)

st.header("Objetivos específicos")
st.text(
    "- Analizar variables demográficas, financieras y de interacción "
    "para identificar patrones de aceptación.\n"
    "- Evaluar la influencia del canal de contacto y del momento de la llamada.\n"
    "- Aplicar modelos de clasificación para predecir la aceptación del producto.\n"
    "- Visualizar los resultados para apoyar la toma de decisiones del negocio."
)