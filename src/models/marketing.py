import pandas as pd
import streamlit as st
import os
import json
import pickle


@st.cache_resource
def load_model_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # src/models
    SRC_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))  # src
    MODEL_PATH = os.path.join(SRC_DIR, "scripts", "artifacts", "modelo_catboost_optimizado.pkl")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No se encontró el modelo en: {MODEL_PATH}")

    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def get_model():
    data = load_model_data()
    return data["model"]


def get_model_metrics():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

    json_path = os.path.join(PROJECT_ROOT, "scripts", "artifacts", "model_metrics.json")

    with open(json_path, "r") as f:
        data = json.load(f)

    return (
        data["accuracy"],
        data["precision"],
        data["recall"],
        data["f1_score"],
        data["confusion_matrix"]
    )

def get_feature_importances():
    data = load_model_data()
    model = data["model"]
    feature_names = data["features"]

    importances = model.get_feature_importance()

    df_importancia = pd.DataFrame({
        "Feature": feature_names,
        "Importancia": importances
    }).sort_values(by="Importancia", ascending=False).reset_index(drop=True)

    return df_importancia