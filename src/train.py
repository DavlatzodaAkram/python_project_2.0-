import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


# ==========================================================================
# 1. ЗАГРУЗКА ДАННЫХ И НАСТРОЙКИ
# ==========================================================================
DATA_PATH = os.path.join("data", "bank.csv")
TARGET = "deposit"

NUMERIC_FEATURES = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]

MODEL_PATH = "model.joblib"


def load_data():
    """Загрузка данных из data/bank.csv"""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Файл {DATA_PATH} не найден!")
    return pd.read_csv(DATA_PATH)


# ==========================================================================
# 2. СБОРКА ПАЙПЛАЙНА
# ==========================================================================
def build_pipeline():
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])

    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# ==========================================================================
# 3. ОБУЧЕНИЕ, ОЦЕНКА, СОХРАНЕНИЕ
# ==========================================================================
def main():
    print("=" * 50)
    print("🚀 Обучение модели предсказания депозита")
    print("=" * 50)

    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].map({"yes": 1, "no": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    # --- Сравнение с baseline ---
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_acc = accuracy_score(y_test, baseline.predict(X_test))
    
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    
    model_acc = accuracy_score(y_test, pred)
    model_auc = roc_auc_score(y_test, proba)

    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="roc_auc")

    print(f"baseline accuracy: {base_acc:.3f}")
    print(f"model accuracy:    {model_acc:.3f}")
    print(f"model ROC-AUC:     {model_auc:.3f}")
    print(f"cross-val ROC-AUC: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
    print("=" * 50)

    # --- Сохранить ВЕСЬ пайплайн ---
    joblib.dump(pipe, MODEL_PATH)
    print(f"\nМодель сохранена в {MODEL_PATH}")
    print("Теперь запустите API: uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()

