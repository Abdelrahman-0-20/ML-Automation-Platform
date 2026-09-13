"""ML model training and evaluation functions for the ML Automation Platform."""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def train_models(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    test_size: float = 0.2,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Train and evaluate multiple ML models. Returns results dict."""
    # Prepare data
    X, y = _prepare_data(df, target_column, problem_type)

    # Train/test split
    stratify = y if problem_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify,
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build model list
    models = _build_model_list(problem_type)

    # Train and evaluate
    results = []
    for name, model in models:
        result = _train_single_model(
            name, model, X_train_scaled, y_train, X_test_scaled, y_test,
            problem_type, cv_folds,
        )
        results.append(result)

    return {
        "results": results,
        "problem_type": problem_type,
        "target_column": target_column,
        "feature_columns": X.columns.tolist(),
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }


def _prepare_data(df: pd.DataFrame, target_column: str, problem_type: str):
    """Prepare features and target for training."""
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Handle missing values
    for col in X.columns:
        if X[col].isnull().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode().iloc[0] if len(X[col].mode()) > 0 else "Unknown")

    # Encode categorical features
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Encode target if classification
    if problem_type == "classification" and not pd.api.types.is_numeric_dtype(y):
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))

    return X, y


def _build_model_list(problem_type: str) -> List[tuple]:
    """Build the list of models to train based on problem type."""
    from sklearn.linear_model import (
        ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import (
        ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
        GradientBoostingRegressor, HistGradientBoostingClassifier,
        HistGradientBoostingRegressor, RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    models: list = []

    if problem_type == "regression":
        models = [
            ("Linear Regression", LinearRegression()),
            ("Ridge", Ridge(alpha=1.0)),
            ("Lasso", Lasso(alpha=1.0, max_iter=5000)),
            ("ElasticNet", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000)),
            ("Decision Tree", DecisionTreeRegressor(max_depth=10, random_state=42)),
            ("Random Forest", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Extra Trees", ExtraTreesRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)),
            ("HistGradientBoosting", HistGradientBoostingRegressor(max_iter=100, random_state=42)),
        ]
    else:
        models = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
            ("KNN", KNeighborsClassifier(n_neighbors=5)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=10, random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Extra Trees", ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)),
            ("SVM", SVC(kernel="rbf", probability=True, random_state=42)),
            ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=100, random_state=42)),
        ]

    # Add optional models
    _add_optional_models(models, problem_type)

    return models


def _add_optional_models(models: list, problem_type: str) -> None:
    """Add XGBoost, LightGBM, CatBoost if available."""
    try:
        import xgboost as xgb
        if problem_type == "regression":
            models.append(("XGBoost", xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=42, verbosity=0)))
        else:
            models.append(("XGBoost", xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=42, verbosity=0)))
    except ImportError:
        pass

    try:
        import lightgbm as lgb
        if problem_type == "regression":
            models.append(("LightGBM", lgb.LGBMRegressor(n_estimators=100, max_depth=5, random_state=42, verbose=-1)))
        else:
            models.append(("LightGBM", lgb.LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1)))
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor, CatBoostClassifier
        if problem_type == "regression":
            models.append(("CatBoost", CatBoostRegressor(iterations=100, depth=5, random_seed=42, verbose=0)))
        else:
            models.append(("CatBoost", CatBoostClassifier(iterations=100, depth=5, random_seed=42, verbose=0)))
    except ImportError:
        pass


def _train_single_model(
    name: str, model, X_train_scaled, y_train, X_test_scaled, y_test,
    problem_type: str, cv_folds: int,
) -> Dict[str, Any]:
    """Train a single model and return its results."""
    start_time = time.time()

    try:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        result = {
            "name": name,
            "is_trained": True,
            "model": model,
            "training_time": round(time.time() - start_time, 2),
        }

        if problem_type == "regression":
            result.update({
                "MAE": round(mean_absolute_error(y_test, y_pred), 4),
                "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
                "R2": round(r2_score(y_test, y_pred), 4),
            })
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_folds, scoring="r2")
            result["CV_R2_Mean"] = round(cv_scores.mean(), 4)
            result["CV_R2_Std"] = round(cv_scores.std(), 4)
        else:
            y_proba = model.predict_proba(X_test_scaled) if hasattr(model, "predict_proba") else None
            result.update({
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                "F1": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
            })
            if y_proba is not None and len(np.unique(y_test)) == 2:
                result["ROC_AUC"] = round(roc_auc_score(y_test, y_proba[:, 1]), 4)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_folds, scoring="f1_weighted")
            result["CV_F1_Mean"] = round(cv_scores.mean(), 4)
            result["CV_F1_Std"] = round(cv_scores.std(), 4)
            result["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
            result["feature_names"] = X_train_scaled.columns.tolist() if hasattr(X_train_scaled, "columns") else [f"feature_{i}" for i in range(X_train_scaled.shape[1])]

        return result

    except Exception as e:
        return {"name": name, "is_trained": False, "error": str(e)}


def get_best_model(results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Get the best trained model based on the primary metric."""
    trained = [r for r in results["results"] if r["is_trained"]]
    if not trained:
        return None

    if results["problem_type"] == "regression":
        return max(trained, key=lambda x: x.get("R2", 0))
    return max(trained, key=lambda x: x.get("F1", 0))


def get_best_model_index(results: Dict[str, Any]) -> int:
    """Get the index of the best trained model."""
    trained = [r for r in results["results"] if r["is_trained"]]
    if not trained:
        return -1

    if results["problem_type"] == "regression":
        best = max(trained, key=lambda x: x.get("R2", 0))
    else:
        best = max(trained, key=lambda x: x.get("F1", 0))

    return next(i for i, r in enumerate(results["results"]) if r["name"] == best["name"])
