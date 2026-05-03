import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "creditcard_2023.csv"
MODEL_DIR = BASE_DIR / "models"
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Dataset columns are PCA features + Amount.
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"


def build_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict:
    """Compute common metrics for model comparison dashboard."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
    }
    if y_score is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def train_supervised_models(X_train, X_test, y_train, y_test):
    """Train Random Forest, XGBoost and Logistic Regression models."""
    model_metrics = {}

    # Random Forest for robust non-linear supervised learning.
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    model_metrics["random_forest"] = build_metrics(y_test, rf_pred, rf_proba)
    joblib.dump(rf_model, MODEL_DIR / "random_forest.joblib")

    # XGBoost gives strong tabular performance for fraud patterns.
    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    model_metrics["xgboost"] = build_metrics(y_test, xgb_pred, xgb_proba)
    joblib.dump(xgb_model, MODEL_DIR / "xgboost.joblib")

    # Logistic Regression as a fast linear baseline.
    lr_scaler = StandardScaler()
    X_train_scaled = lr_scaler.fit_transform(X_train)
    X_test_scaled = lr_scaler.transform(X_test)
    lr_model = LogisticRegression(max_iter=1500, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
    model_metrics["logistic_regression"] = build_metrics(y_test, lr_pred, lr_proba)
    joblib.dump({"model": lr_model, "scaler": lr_scaler}, MODEL_DIR / "logistic_regression.joblib")

    return model_metrics


def train_anomaly_models(X_train, y_train, X_test, y_test):
    """Train Isolation Forest and Autoencoder-style model on non-fraud data."""
    model_metrics = {}
    X_train_normal = X_train[y_train == 0]

    # Isolation Forest isolates sparse anomalous points.
    iso_scaler = StandardScaler()
    X_train_norm_scaled = iso_scaler.fit_transform(X_train_normal)
    X_test_scaled = iso_scaler.transform(X_test)

    iso_model = IsolationForest(
        n_estimators=250,
        contamination=0.5,
        random_state=42,
        n_jobs=-1,
    )
    iso_model.fit(X_train_norm_scaled)
    iso_raw_pred = iso_model.predict(X_test_scaled)
    iso_pred = np.where(iso_raw_pred == -1, 1, 0)
    iso_scores = -iso_model.score_samples(X_test_scaled)
    model_metrics["isolation_forest"] = build_metrics(y_test, iso_pred, iso_scores)
    joblib.dump({"model": iso_model, "scaler": iso_scaler}, MODEL_DIR / "isolation_forest.joblib")

    # MLPRegressor is used as an autoencoder by reconstructing input features.
    ae_scaler = StandardScaler()
    X_train_ae = ae_scaler.fit_transform(X_train_normal)
    X_test_ae = ae_scaler.transform(X_test)

    autoencoder = MLPRegressor(
        hidden_layer_sizes=(24, 12, 24),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=1e-5,
        max_iter=60,
        random_state=42,
        early_stopping=True,
    )
    autoencoder.fit(X_train_ae, X_train_ae)

    reconstruction_train = autoencoder.predict(X_train_ae)
    train_error = np.mean((X_train_ae - reconstruction_train) ** 2, axis=1)
    threshold = float(np.percentile(train_error, 95))

    reconstruction_test = autoencoder.predict(X_test_ae)
    test_error = np.mean((X_test_ae - reconstruction_test) ** 2, axis=1)
    ae_pred = (test_error > threshold).astype(int)

    model_metrics["autoencoder"] = build_metrics(y_test, ae_pred, test_error)
    joblib.dump(
        {"model": autoencoder, "scaler": ae_scaler, "threshold": threshold},
        MODEL_DIR / "autoencoder.joblib",
    )

    return model_metrics


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Stratified split keeps fraud/non-fraud balance in train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Module-level variable used by unsupervised trainer to filter normal rows.
    y_train = y_train.reset_index(drop=True)
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    metrics = {}
    metrics.update(train_supervised_models(X_train, X_test, y_train, y_test))
    metrics.update(train_anomaly_models(X_train, y_train, X_test, y_test))

    artifacts = {
        "feature_columns": FEATURE_COLUMNS,
        "dataset_shape": [int(df.shape[0]), int(df.shape[1])],
        "class_distribution": y.value_counts().to_dict(),
        "model_metrics": metrics,
    }

    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print("Training completed. Models and metrics saved successfully.")
