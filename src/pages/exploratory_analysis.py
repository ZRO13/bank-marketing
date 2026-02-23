import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.bank_data import get_bank_data
from src.models import marketing
bank_data = get_bank_data()
feature_importances_df = marketing.get_feature_importances()

st.title("📊 Análisis Exploratorio de Datos – SmartBank")

c1, c2, c3 = st.columns(3)

c1.metric("Total Clientes", len(bank_data))
c2.metric(
    "Tasa de Aceptación",
    f"{(bank_data['y'] == 'yes').mean():.1%}"
)
c3.metric(
    "Duración Promedio de Llamada (seg)",
    f"{bank_data['duration'].mean():.0f}"
)

with st.expander("Ver datos históricos de campañas"):
    st.dataframe(bank_data, use_container_width=True)

with st.expander("Variables más influyentes", expanded=True):
    st.subheader("Factores clave en la aceptación del producto")
    st.write(
        "El siguiente gráfico muestra la relevancia de cada variable "
        "en la predicción de aceptación de inversiones a plazo fijo."
    )

    fig, ax = plt.subplots()
    sns.barplot(
        x="Importancia",
        y="Feature",
        data=feature_importances_df,
        palette="viridis",
        ax=ax
    )
    st.pyplot(fig)

st.subheader("Relación entre duración de llamada y aceptación")
col_a, col_b = st.columns(2)

with col_a:
    fig, ax = plt.subplots()
    sns.boxplot(
        x="y",
        y="duration",
        data=bank_data,
        palette="Set2",
        ax=ax
    )
    ax.set_title("Duración de llamada vs Aceptación")
    st.pyplot(fig)

with col_b:
    fig, ax = plt.subplots()
    sns.boxplot(
        x="y",
        y="age",
        data=bank_data,
        palette="Set2",
        ax=ax
    )
    ax.set_title("Edad del cliente vs Aceptación")
    st.pyplot(fig)

st.subheader("Mapa de Calor de Variables Numéricas")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    bank_data.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)
st.pyplot(fig)