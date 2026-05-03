import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
ARTIFACT_DIR = BASE_DIR / "artifacts"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
DATA_PATH = BASE_DIR.parent / "creditcard_2023.csv"

app = Flask(__name__)
CORS(app)


def load_artifacts():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    models = {
        "random_forest": joblib.load(MODEL_DIR / "random_forest.joblib"),
        "xgboost": joblib.load(MODEL_DIR / "xgboost.joblib"),
        "logistic_regression": joblib.load(MODEL_DIR / "logistic_regression.joblib"),
        "isolation_forest": joblib.load(MODEL_DIR / "isolation_forest.joblib"),
        "autoencoder": joblib.load(MODEL_DIR / "autoencoder.joblib"),
    }
    return metrics, models


METRICS, MODELS = load_artifacts()
FEATURE_COLUMNS = METRICS["feature_columns"]
SUPPORTED_MODELS = {
    "random_forest",
    "xgboost",
    "logistic_regression",
    "isolation_forest",
    "autoencoder",
}


def load_sample_inputs():
    """Load one legitimate and one fraud sample for frontend autofill buttons."""
    default_features = {col: 0.0 for col in FEATURE_COLUMNS}
    try:
        df = pd.read_csv(DATA_PATH, usecols=FEATURE_COLUMNS + ["Class"])
        legit_row = df[df["Class"] == 0].iloc[0][FEATURE_COLUMNS].to_dict()
        fraud_row = df[df["Class"] == 1].iloc[0][FEATURE_COLUMNS].to_dict()
        return {"legitimate": legit_row, "fraud": fraud_row}
    except Exception:
        return {"legitimate": default_features, "fraud": default_features}


SAMPLE_INPUTS = load_sample_inputs()


def build_confusion_matrices():
    """Expose confusion matrix for each trained model in analytics payload."""
    matrices = {}
    for model_name, metric_values in METRICS.get("model_metrics", {}).items():
        matrices[model_name] = metric_values.get("confusion_matrix", [[0, 0], [0, 0]])
    return matrices


CONFUSION_MATRICES = build_confusion_matrices()


def prepare_input(payload: dict):
    # Keep exact column ordering used in training.
    values = [float(payload.get(col, 0.0)) for col in FEATURE_COLUMNS]
    return pd.DataFrame([values], columns=FEATURE_COLUMNS, dtype=np.float64)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "message": "Flask fraud API is running"})


@app.get("/api/analytics")
def analytics():
    analytics_payload = {
        **METRICS,
        "sample_inputs": SAMPLE_INPUTS,
        "supported_models": sorted(SUPPORTED_MODELS),
        "confusion_matrices": CONFUSION_MATRICES,
    }
    return jsonify(analytics_payload)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    selected_model = payload.get("model_name", "random_forest")
    if selected_model not in SUPPORTED_MODELS:
        return (
            jsonify(
                {
                    "error": f"Unsupported model_name '{selected_model}'",
                    "supported_models": sorted(SUPPORTED_MODELS),
                }
            ),
            400,
        )

    x_input = prepare_input(payload)

    # Run inference only for the selected model from frontend.
    if selected_model == "random_forest":
        model = MODELS["random_forest"]
        fraud_probability = float(model.predict_proba(x_input)[0][1])
        prediction = int(fraud_probability >= 0.5)
        details = {"fraud_probability": fraud_probability}
    elif selected_model == "xgboost":
        model = MODELS["xgboost"]
        fraud_probability = float(model.predict_proba(x_input)[0][1])
        prediction = int(fraud_probability >= 0.5)
        details = {"fraud_probability": fraud_probability}
    elif selected_model == "logistic_regression":
        bundle = MODELS["logistic_regression"]
        x_scaled = bundle["scaler"].transform(x_input)
        fraud_probability = float(bundle["model"].predict_proba(x_scaled)[0][1])
        prediction = int(fraud_probability >= 0.5)
        details = {"fraud_probability": fraud_probability}
    elif selected_model == "isolation_forest":
        bundle = MODELS["isolation_forest"]
        x_scaled = bundle["scaler"].transform(x_input)
        raw_pred = int(bundle["model"].predict(x_scaled)[0])
        anomaly_score = float(-bundle["model"].score_samples(x_scaled)[0])
        prediction = 1 if raw_pred == -1 else 0
        details = {"anomaly_score": anomaly_score}
    else:
        bundle = MODELS["autoencoder"]
        x_scaled = bundle["scaler"].transform(x_input)
        x_recon = bundle["model"].predict(x_scaled)
        reconstruction_error = float(np.mean((x_scaled - x_recon) ** 2))
        threshold = float(bundle["threshold"])
        prediction = int(reconstruction_error > threshold)
        details = {"reconstruction_error": reconstruction_error, "threshold": threshold}

    return jsonify(
        {
            "selected_model": selected_model,
            "prediction": prediction,
            "label": "Fraudulent" if prediction == 1 else "Legitimate",
            "details": details,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
