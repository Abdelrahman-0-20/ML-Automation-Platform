"""Data profiling functions for the ML Automation Platform."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def profile_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Profile the dataset and return a comprehensive summary."""
    profile: Dict[str, Any] = {
        "rows": len(df),
        "columns": len(df.columns),
        "numerical_columns": [],
        "categorical_columns": [],
        "datetime_columns": [],
        "missing_summary": {},
        "missing_percentage": 0.0,
        "duplicates": 0,
        "column_profiles": {},
        "potential_id_columns": [],
        "constant_columns": [],
        "near_constant_columns": [],
        "high_cardinality_columns": [],
    }

    # Column types
    profile["numerical_columns"] = df.select_dtypes(include=[np.number]).columns.tolist()
    profile["categorical_columns"] = df.select_dtypes(include=["object", "category"]).columns.tolist()
    profile["datetime_columns"] = df.select_dtypes(include=["datetime"]).columns.tolist()

    # Missing values
    missing = df.isnull().sum()
    profile["missing_summary"] = missing[missing > 0].to_dict() if missing.any() else {}
    profile["missing_percentage"] = round(
        missing.sum() / (df.shape[0] * df.shape[1]) * 100, 2
    )

    # Duplicates
    profile["duplicates"] = int(df.duplicated().sum())

    # Per-column profiles
    for col in df.columns:
        col_info = _profile_column(df, col)
        profile["column_profiles"][col] = col_info

    # ID columns
    profile["potential_id_columns"] = _detect_id_columns(df)

    # Constant / near-constant columns
    profile["constant_columns"], profile["near_constant_columns"] = _detect_constant_columns(df)

    # High cardinality
    profile["high_cardinality_columns"] = _detect_high_cardinality(df, profile["categorical_columns"])

    return profile


def _profile_column(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Profile a single column."""
    dtype_str = str(df[col].dtype)
    missing_count = int(df[col].isnull().sum())
    missing_pct = round(missing_count / len(df) * 100, 2)
    unique_count = int(df[col].nunique())
    unique_pct = round(unique_count / len(df) * 100, 2)

    col_info: Dict[str, Any] = {
        "dtype": dtype_str,
        "missing": missing_count,
        "missing_pct": missing_pct,
        "unique": unique_count,
        "unique_pct": unique_pct,
    }

    if col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        col_info.update({
            "mean": float(series.mean()) if len(series) > 0 else None,
            "median": float(series.median()) if len(series) > 0 else None,
            "std": float(series.std()) if len(series) > 0 else None,
            "min": float(series.min()) if len(series) > 0 else None,
            "max": float(series.max()) if len(series) > 0 else None,
        })
    else:
        top_vals = df[col].value_counts().head(5)
        col_info["top_values"] = [
            {"value": str(v), "count": int(c)} for v, c in top_vals.items()
        ]

    return col_info


def _detect_id_columns(df: pd.DataFrame) -> List[str]:
    """Detect potential ID/identifier columns."""
    candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key"]):
            if df[col].nunique() > len(df) * 0.95:
                candidates.append(col)
    return candidates


def _detect_constant_columns(df: pd.DataFrame) -> tuple:
    """Detect constant and near-constant columns."""
    constant_cols = []
    near_constant_cols = []

    for col in df.columns:
        unique_count = df[col].nunique()
        if unique_count <= 1:
            constant_cols.append(col)
        elif unique_count == 2:
            mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100
            if mode_pct > 95:
                near_constant_cols.append(col)

    return constant_cols, near_constant_cols


def _detect_high_cardinality(df: pd.DataFrame, categorical_cols: list) -> List[Dict[str, Any]]:
    """Detect high cardinality categorical columns."""
    high_card = []
    for col in categorical_cols:
        n_unique = df[col].nunique()
        if n_unique > 50:
            high_card.append({"column": col, "unique_count": n_unique})
    return high_card
