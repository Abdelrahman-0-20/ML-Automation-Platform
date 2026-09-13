"""Model explainability functions for the ML Automation Platform."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st


def generate_explanations(model_data: Dict[str, Any], model_index: int) -> Dict[str, Any]:
    """Generate model explainability analysis including SHAP and permutation importance."""
    results = model_data["results"]
    if model_index >= len(results) or not results[model_index].get("is_trained"):
        return {"error": "Model not trained"}

    model_info = results[model_index]
    model = model_info["model"]
    scaler = model_info["scaler"]
    X_train = model_data["X_train"]
    X_test = model_data["X_test"]
    y_test = model_data["y_test"]
    feature_names = model_info.get(
        "feature_names",
        X_train.columns.tolist() if hasattr(X_train, "columns")
        else [f"feature_{i}" for i in range(X_train.shape[1])],
    )

    X_test_scaled = scaler.transform(X_test)
    explanations: Dict[str, Any] = {}

    # Feature importance (tree-based models)
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)
        explanations["feature_importance"] = importance_df
        explanations["top_features"] = importance_df.head(10).to_dict("records")

    # SHAP values
    _compute_shap(explanations, model, X_train, X_test_scaled, feature_names, y_test)

    # Permutation importance
    _compute_permutation_importance(explanations, model, X_test_scaled, y_test, feature_names)

    return explanations


def _compute_shap(explanations: dict, model, X_train, X_test_scaled, feature_names, y_test) -> None:
    """Compute SHAP values for the model."""
    try:
        import shap

        # Choose explainer
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.KernelExplainer(model.predict, X_train[:100])

        shap_values = explainer.shap_values(X_test_scaled[:100])

        # Handle multi-class SHAP (returns list)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        explanations["shap_values"] = shap_values
        explanations["shap_summary"] = {
            "mean_abs_shap": np.abs(shap_values).mean(axis=0).tolist(),
            "features": feature_names,
        }

        shap_importance = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature": feature_names,
            "shap_importance": shap_importance,
        }).sort_values("shap_importance", ascending=False)
        explanations["shap_ranking"] = shap_df.to_dict("records")

    except Exception as e:
        explanations["shap_error"] = str(e)


def _compute_permutation_importance(explanations: dict, model, X_test_scaled, y_test, feature_names) -> None:
    """Compute permutation importance for the model."""
    try:
        from sklearn.inspection import permutation_importance

        perm_result = permutation_importance(
            model, X_test_scaled, y_test, n_repeats=10, random_state=42, n_jobs=-1,
        )

        perm_df = pd.DataFrame({
            "feature": feature_names,
            "importance_mean": perm_result.importances_mean,
            "importance_std": perm_result.importances_std,
        }).sort_values("importance_mean", ascending=False)
        explanations["permutation_importance"] = perm_df.to_dict("records")

    except Exception as e:
        explanations["permutation_error"] = str(e)
