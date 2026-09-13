"""Data cleaning functions for the ML Automation Platform."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import KNNImputer, IterativeImputer


def impute_column(df: pd.DataFrame, col: str, method: str) -> pd.DataFrame:
    """Impute missing values in a single column."""
    df = df.copy()

    if method == "mean" and pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].mean())
    elif method == "median" and pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    elif method == "mode":
        mode_val = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else "Unknown"
        df[col] = df[col].fillna(mode_val)
    elif method == "constant":
        df[col] = df[col].fillna("Unknown")
    elif method == "knn":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            imputer = KNNImputer(n_neighbors=5)
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    elif method == "iterative":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            imputer = IterativeImputer(max_iter=10, random_state=42)
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

    return df


def handle_outliers(df: pd.DataFrame, col: str, method: str = "keep") -> pd.DataFrame:
    """Handle outliers in a column using various methods."""
    df = df.copy()
    series = df[col].dropna()
    if len(series) == 0:
        return df

    if method == "keep":
        return df
    elif method == "remove":
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    elif method == "cap":
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
    elif method == "winsorize":
        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def remove_outliers_iqr(df: pd.DataFrame, col: str, multiplier: float = 1.5) -> Tuple[pd.DataFrame, int]:
    """Remove outliers using IQR method. Returns (filtered_df, removed_count)."""
    df = df.copy()
    series = df[col].dropna()
    if len(series) == 0:
        return df, 0

    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR

    mask = (df[col] >= lower_bound) & (df[col] <= upper_bound)
    removed = int((~mask).sum())
    return df[mask], removed


def clean_data(df: pd.DataFrame, issues: List[Dict[str, Any]], auto_apply: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """Apply cleaning operations based on quality issues. Returns (cleaned_df, applied_actions)."""
    df = df.copy()
    applied_actions: List[str] = []

    for issue in issues:
        if not auto_apply and issue["suggested_action"] not in ["apply", "exclude"]:
            continue

        col = issue.get("column")
        action = issue["suggested_action"]
        category = issue["category"]

        if action == "exclude" and col and col in df.columns:
            df = df.drop(columns=[col])
            applied_actions.append(f"Excluded column: {col}")

        elif action == "apply" and col:
            params = issue.get("action_params", {})

            if category == "missing_values":
                method = params.get("method", "median")
                df = impute_column(df, col, method)
                applied_actions.append(f"Imputed {col} using {method}")

            elif category == "duplicates":
                initial_len = len(df)
                df = df.drop_duplicates()
                applied_actions.append(f"Removed {initial_len - len(df)} duplicates")

            elif category == "impossible_values":
                fix = params.get("fix")
                if fix == "replace_negative":
                    df.loc[df[col] < 0, col] = np.nan
                    df[col] = df[col].fillna(df[col].median())
                    applied_actions.append(f"Replaced negative values in {col}")
                elif fix == "replace_outliers":
                    df.loc[df[col] > 120, col] = np.nan
                    df[col] = df[col].fillna(df[col].median())
                    applied_actions.append(f"Replaced outlier values in {col}")

            elif category == "skewness" and params.get("transform") == "log":
                if (df[col] > 0).all():
                    df[f"{col}_log"] = np.log(df[col])
                    applied_actions.append(f"Created log transform for {col}")

    return df, applied_actions
