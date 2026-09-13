"""Feature engineering functions for the ML Automation Platform."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression,
)
from sklearn.preprocessing import LabelEncoder


def engineer_features(
    df: pd.DataFrame,
    problem_type: str,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform feature engineering and return results dict."""
    df_engineered = df.copy()
    features_created: list = []
    features_removed: list = []

    # 1. Datetime feature extraction
    _extract_datetime_features(df_engineered, features_created)

    # 2. Text feature extraction
    _extract_text_features(df_engineered, features_created, features_removed)

    # 3. Numerical transformations
    _apply_numerical_transformations(df_engineered, target_column, features_created)

    # 4. Categorical encoding
    _encode_categorical(df_engineered, target_column, features_created, features_removed)

    # 5. Feature selection
    if target_column and target_column in df_engineered.columns:
        _select_features(df_engineered, target_column, problem_type, features_created)

    return {
        "df": df_engineered,
        "features_created": features_created,
        "features_removed": features_removed,
        "original_columns": list(df.columns),
        "engineered_columns": list(df_engineered.columns),
        "feature_count_original": len(df.columns),
        "feature_count_engineered": len(df_engineered.columns),
    }


def _extract_datetime_features(df: pd.DataFrame, features_created: list) -> None:
    """Extract datetime features from datetime columns."""
    datetime_cols = df.select_dtypes(include=["datetime"]).columns

    for col in datetime_cols:
        series = df[col]
        for suffix, accessor in [
            ("_year", "dt.year"),
            ("_month", "dt.month"),
            ("_day_of_week", "dt.dayofweek"),
            ("_quarter", "dt.quarter"),
            ("_day_of_year", "dt.dayofyear"),
        ]:
            df[f"{col}{suffix}"] = getattr(series, accessor.split(".")[1])
            features_created.append(f"{col}{suffix}")

        if series.dt.hour.nunique() > 1:
            df[f"{col}_hour"] = series.dt.hour
            features_created.append(f"{col}_hour")

        df[f"{col}_is_weekend"] = (series.dt.dayofweek >= 5).astype(int)
        features_created.append(f"{col}_is_weekend")

        df[f"{col}_week_of_year"] = series.dt.isocalendar().week.astype(int)
        features_created.append(f"{col}_week_of_year")


def _extract_text_features(df: pd.DataFrame, features_created: list, features_removed: list) -> None:
    """Extract text features from object columns."""
    text_candidates = df.select_dtypes(include=["object"]).columns

    for col in text_candidates:
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key", "code"]):
            continue

        series = df[col].fillna("")

        # Check if it's actually text
        avg_length = series.str.len().mean()
        if avg_length > 5 and series.str.match(r"^[A-Za-z\s]+$", na=False).mean() < 0.8:
            continue

        df[f"{col}_char_count"] = series.str.len()
        features_created.append(f"{col}_char_count")

        df[f"{col}_word_count"] = series.str.split().str.len()
        features_created.append(f"{col}_word_count")

        df[f"{col}_avg_word_length"] = series.str.split().apply(
            lambda x: np.mean([len(w) for w in x]) if len(x) > 0 else 0
        )
        features_created.append(f"{col}_avg_word_length")

        df = df.drop(columns=[col])
        features_removed.append(col)


def _apply_numerical_transformations(df: pd.DataFrame, target_column: Optional[str], features_created: list) -> None:
    """Apply log transformations to skewed numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_column and target_column in numeric_cols:
        numeric_cols.remove(target_column)

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) > 0 and (series > 0).all():
            skewness = series.skew()
            if abs(skewness) > 2:
                df[f"{col}_log"] = np.log(df[col])
                features_created.append(f"{col}_log")


def _encode_categorical(df: pd.DataFrame, target_column: Optional[str], features_created: list, features_removed: list) -> None:
    """Encode categorical columns."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in cat_cols:
        n_unique = df[col].nunique()

        if n_unique > 50 and target_column is None:
            continue

        if n_unique <= 10:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col].fillna("Missing").astype(str))
            features_created.append(f"{col}_encoded")
            df = df.drop(columns=[col])
            features_removed.append(col)
        else:
            df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=True)
            features_removed.append(col)


def _select_features(df: pd.DataFrame, target_column: str, problem_type: str, features_created: list) -> None:
    """Select top-K features using ANOVA F-value."""
    y = df[target_column]
    feature_cols = [c for c in df.columns if c != target_column]
    numeric_features = df[feature_cols].select_dtypes(include=[np.number])

    if len(numeric_features.columns) == 0:
        return

    X_num = numeric_features.fillna(numeric_features.median())
    k = min(20, len(X_num.columns))

    selector = SelectKBest(f_classif if problem_type != "regression" else f_regression, k=k)

    try:
        selector.fit(X_num, y)
        mask = selector.get_support()
        selected_cols = X_num.columns[mask].tolist()
        non_numeric = [c for c in feature_cols if c not in selected_cols]
        cols_to_keep = selected_cols + non_numeric
        if target_column in df.columns:
            cols_to_keep.append(target_column)
        df = df[cols_to_keep]
    except Exception:
        pass
