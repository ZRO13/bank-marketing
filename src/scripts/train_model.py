# ==========================================
# PROYECTO IA - CATBOOST OPTIMIZADO
# ==========================================

import pandas as pd
import numpy as np
import pickle
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    f1_score
)

from catboost import CatBoostClassifier

# =========================
# CREAR CARPETA ARTIFACTS
# =========================
os.makedirs("artifacts", exist_ok=True)

# =========================
# 1. CARGAR DATASET
# =========================
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "src/data", "bank_marketing.csv")

df = pd.read_csv(DATA_PATH, sep=';')

df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.drop(columns=["duration"], errors="ignore")

df["y"] = df["y"].map({"no": 0, "yes": 1})

num_cols = df.select_dtypes(include=["int64", "float64"]).columns
cat_cols = df.select_dtypes(include=["object"]).columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna("unknown")


X = df.drop(columns=["y"])
y = df["y"]

cat_features = X.select_dtypes(include=["object"]).columns.tolist()


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()


cat_model = CatBoostClassifier(
    iterations=500,
    learning_rate=0.05,
    depth=6,
    eval_metric='F1',
    scale_pos_weight=scale_pos_weight,
    random_seed=42,
    verbose=100
)

cat_model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_test, y_test)
)


y_prob = cat_model.predict_proba(X_test)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_threshold = thresholds[np.argmax(f1_scores)]

y_pred = (y_prob >= best_threshold).astype(int)


accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
conf_matrix = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy)
print("F1 Score:", f1)
print("ROC AUC:", roc_auc)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


metrics = {
    "accuracy": float(accuracy),
    "precision": float(classification_report(y_test, y_pred, output_dict=True)["1"]["precision"]),
    "recall": float(classification_report(y_test, y_pred, output_dict=True)["1"]["recall"]),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "confusion_matrix": conf_matrix.tolist()
}

with open("artifacts/model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nMétricas guardadas en artifacts/model_metrics.json")


modelo_data = {
    "model": cat_model,
    "threshold": float(best_threshold),
    "features": X.columns.tolist(),
    "cat_features": cat_features
}

with open("artifacts/modelo_catboost_optimizado.pkl", "wb") as file:
    pickle.dump(modelo_data, file)

print("\nModelo exportado correctamente en artifacts/")