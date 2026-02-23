import pandas as pd
import streamlit as st

@st.cache_data
def get_bank_data():
    """
    Carga y prepara los datos de campañas bancarias
    """
    # Leer CSV usando ; como separador
    df = pd.read_csv("./src/data/bank_marketing.csv", sep=';')

    # Detectar columna objetivo real
    possible_targets = ["y", "deposit", "response", "subscribed"]
    target = next((c for c in possible_targets if c in df.columns), None)

    if target is None:
        raise ValueError(
            "No se encontró la columna objetivo en el dataset "
            "(y / deposit / response / subscribed)"
        )

    # Normalizar nombre
    df = df.rename(columns={target: "y"})

    # Normalizar valores a minúsculas
    df["y"] = df["y"].astype(str).str.lower()

    return df