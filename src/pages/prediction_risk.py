# ==========================================
# Streamlit - Predicción Campaña Bancaria (CATBOOST)
# ==========================================
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path




@st.cache_resource
def load_model():
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    model_path = BASE_DIR / "src/scripts" / "artifacts" / "modelo_catboost_optimizado.pkl"

    with open(model_path, "rb") as f:
        data = pickle.load(f)
    model = data["model"]
    threshold = data["threshold"]
    model_features = data["features"]

    return model, threshold, model_features


model, threshold, model_features = load_model()


st.title("Predicción de Contratación de Campaña Bancaria")


col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Edad", 18, 100, 30)
    pdays = st.number_input("Días desde último contacto", -1, 1000, -1)
    emp_var_rate = st.number_input("Tasa variación empleo", value=1.1)
    contact = st.selectbox("Tipo contacto", ['cellular','telephone'])

with col2:
    campaign = st.number_input("Nº contactos campaña", 1, 50, 1)
    previous = st.number_input("Nº contactos previos", 0, 50, 0)
    cons_price_idx = st.number_input("Índice precio consumidor", value=93.0)
    month = st.selectbox("Mes contacto",
                         ['jan','feb','mar','apr','may','jun','jul','aug',
                          'sep','oct','nov','dec'])

with col3:
    cons_conf_idx = st.number_input("Índice confianza consumidor", value=20.0)
    euribor3m = st.number_input("Euribor 3m", value=4.0)
    nr_employed = st.number_input("Nº empleados", value=5000)
    day_of_week = st.selectbox("Día semana", ['mon','tue','wed','thu','fri'])

col4, col5, col6 = st.columns(3)

with col4:
    job = st.selectbox("Trabajo",
        ['admin.','blue-collar','entrepreneur','housemaid',
         'management','retired','self-employed','services',
         'student','technician','unemployed','unknown'])

with col5:
    marital = st.selectbox("Estado civil",
        ['divorced','married','single','unknown'])
    education = st.selectbox("Educación",
        ['primary','secondary','tertiary','unknown'])

with col6:
    default = st.selectbox("¿Tiene crédito en default?",
        ['no','yes','unknown'])
    housing = st.selectbox("Vivienda propia?", ['yes','no'])
    loan = st.selectbox("Préstamo personal?", ['yes','no'])
    poutcome = st.selectbox("Resultado campaña previa",
        ['failure','nonexistent','success'])



input_dict = {
    'age': age,
    'campaign': campaign,
    'pdays': pdays,
    'previous': previous,
    'emp.var.rate': emp_var_rate,
    'cons.price.idx': cons_price_idx,
    'cons.conf.idx': cons_conf_idx,
    'euribor3m': euribor3m,
    'nr.employed': nr_employed,
    'job': job,
    'marital': marital,
    'education': education,
    'default': default,
    'housing': housing,
    'loan': loan,
    'contact': contact,
    'month': month,
    'day_of_week': day_of_week,
    'poutcome': poutcome
}

data = pd.DataFrame([input_dict])

data = data[model_features]



proba = model.predict_proba(data)[0]
pred = 1 if proba[1] >= threshold else 0



st.subheader("Resultados de la Predicción")
st.write(f"Probabilidad NO contratar: {proba[0]:.3%}")
st.write(f"Probabilidad CONTRATAR: {proba[1]:.3%}")

if pred == 1:
    st.success("Predicción final: CONTRATAR")
else:
    st.error("Predicción final: NO CONTRATAR")