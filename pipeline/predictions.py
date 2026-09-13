"""Prediction functions for the ML Automation Platform."""

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def predict_single(model_data: Dict[str, Any], input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Make a single prediction using the best trained model."""
    model_info = _get_best_model_info(model_data)
    if model_info is None:
        return {"error": "No trained model available"}

    model = model_info["model"]
    scaler = model_info["scaler"]
    feature_names = model_data["feature_columns"]

    # Prepare input
    input_df = pd.DataFrame([input_data])

    # Ensure all features are present
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[feature_names]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]

    result = {
        "prediction": float(prediction) if isinstance(prediction, (np.integer, np.floating)) else prediction,
    }

    # Add probability for classification
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_scaled)[0]

        if len(proba) == 2:
            result["probability"] = float(max(proba))
            result["class_probabilities"] = {
                "class_0": float(proba[0]),
                "class_1": float(proba[1]),
            }
            risk_prob = max(proba)
            if risk_prob >= 0.7:
                result["risk_category"] = "HIGH"
            elif risk_prob >= 0.4:
                result["risk_category"] = "MEDIUM"
            else:
                result["risk_category"] = "LOW"
        else:
            result["probabilities"] = {f"class_{i}": float(p) for i, p in enumerate(proba)}
            result["predicted_class"] = int(np.argmax(proba))

    return result


def predict_batch(model_data: Dict[str, Any], batch_df: pd.DataFrame) -> pd.DataFrame:
    """Make batch predictions using the best trained model."""
    model_info = _get_best_model_info(model_data)
    if model_info is None:
        batch_df["prediction"] = None
        return batch_df

    model = model_info["model"]
    scaler = model_info["scaler"]
    feature_names = model_data["feature_columns"]

    # Prepare data
    batch_processed = batch_df.copy()

    # Ensure all features are present
    for col in feature_names:
        if col not in batch_processed.columns:
            batch_processed[col] = 0

    # Reorder columns
    batch_processed = batch_processed[feature_names]

    # Handle missing values
    for col in batch_processed.columns:
        if batch_processed[col].isnull().any():
            if pd.api.types.is_numeric_dtype(batch_processed[col]):
                batch_processed[col] = batch_processed[col].fillna(batch_processed[col].median())
            else:
                batch_processed[col] = batch_processed[col].fillna("Unknown")

    # Encode categorical
    for col in batch_processed.columns:
        if not pd.api.types.is_numeric_dtype(batch_processed[col]):
            le = LabelEncoder()
            batch_processed[col] = le.fit_transform(batch_processed[col].astype(str))

    # Scale
    batch_scaled = scaler.transform(batch_processed)

    # Predict
    predictions = model.predict(batch_scaled)

    result_df = batch_df.copy()
    result_df["prediction"] = predictions

    # Add probabilities for classification
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch_scaled)

        if len(probas[0]) == 2:
            result_df["probability"] = probas[:, 1]
            result_df["risk_category"] = result_df["probability"].apply(
                lambda x: "HIGH" if x >= 0.7 else ("MEDIUM" if x >= 0.4 else "LOW")
            )

    return result_df


def _get_best_model_info(model_data: Dict[str, Any]) -> Dict[str, Any] | None:
    """Get the best trained model's info from model_data."""
    trained = [r for r in model_data["results"] if r.get("is_trained")]
    if not trained:
        return None

    if model_data.get("problem_type") == "regression":
        best = max(trained, key=lambda x: x.get("R2", 0))
    else:
        best = max(trained, key=lambda x: x.get("F1", 0))

    return best
