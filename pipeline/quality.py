"""Data quality analysis functions for the ML Automation Platform."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.config import (
    AGE_KEYWORDS,
    HIGH_CARDINALITY_THRESHOLD,
    IMBALANCE_RATIO_THRESHOLD,
    MISSING_CRITICAL_THRESHOLD,
    MISSING_HIGH_THRESHOLD,
    MISSING_INFO_THRESHOLD,
    MISSING_WARNING_THRESHOLD,
    NEAR_CONSTANT_MODE_THRESHOLD,
    SKEWNESS_LOG_THRESHOLD,
    SKEWNESS_THRESHOLD,
)


def analyze_data_quality(df: pd.DataFrame, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Analyze data quality and generate a list of issues with recommendations."""
    issues: List[Dict[str, Any]] = []

    # Overall missing percentage
    if profile["missing_percentage"] > MISSING_HIGH_THRESHOLD:
        issues.append(_issue(
            severity="warning",
            category="missing_values",
            column=None,
            description=f"High overall missing rate: {profile['missing_percentage']}%",
            recommendation="Consider data collection improvements or robust imputation strategies.",
            suggested_action="review",
        ))

    # Per-column analysis
    for col, col_info in profile["column_profiles"].items():
        _analyze_column(df, col, col_info, issues)

    # Duplicates
    if profile["duplicates"] > 0:
        dup_pct = (profile["duplicates"] / len(df)) * 100
        issues.append(_issue(
            severity="warning" if dup_pct < 5 else "critical",
            category="duplicates",
            column=None,
            description=f"Found {profile['duplicates']} duplicate rows ({dup_pct:.2f}%)",
            recommendation="Remove duplicates to avoid biasing the model.",
            suggested_action="apply",
        ))

    return issues


def _analyze_column(df: pd.DataFrame, col: str, col_info: Dict[str, Any], issues: List[Dict[str, Any]]) -> None:
    """Analyze a single column for quality issues."""
    # Missing values
    if col_info["missing_pct"] > MISSING_CRITICAL_THRESHOLD:
        issues.append(_issue(
            severity="critical", category="missing_values", column=col,
            description=f"Column '{col}' has {col_info['missing_pct']}% missing values",
            recommendation="Consider dropping this column or using advanced imputation.",
            suggested_action="exclude",
        ))
    elif col_info["missing_pct"] > MISSING_WARNING_THRESHOLD:
        method = "median" if col_info["dtype"] in ["int64", "float64"] else "mode"
        issues.append(_issue(
            severity="warning", category="missing_values", column=col,
            description=f"Column '{col}' has {col_info['missing_pct']}% missing values",
            recommendation="Consider imputation. Median for numeric, mode for categorical.",
            suggested_action="apply",
            action_params={"method": method},
        ))
    elif col_info["missing_pct"] > MISSING_INFO_THRESHOLD:
        issues.append(_issue(
            severity="info", category="missing_values", column=col,
            description=f"Column '{col}' has {col_info['missing_pct']}% missing values",
            recommendation="Minor missing values can be handled with simple imputation.",
            suggested_action="ignore",
        ))

    # Constant columns
    if col_info["unique"] <= 1:
        issues.append(_issue(
            severity="warning", category="constant_column", column=col,
            description=f"Column '{col}' is constant",
            recommendation="Constant columns provide no predictive value. Consider excluding.",
            suggested_action="exclude",
        ))

    # Near-constant categorical
    if (col_info["unique"] == 2 and col_info["unique_pct"] < 5
            and col in profile.get("categorical_columns", [])):
        mode_val = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else None
        mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100 if len(df[col].value_counts()) > 0 else 0
        if mode_pct > NEAR_CONSTANT_MODE_THRESHOLD:
            issues.append(_issue(
                severity="warning", category="near_constant", column=col,
                description=f"Column '{col}' is nearly constant ({mode_pct:.1f}% '{mode_val}')",
                recommendation="Near-constant columns provide minimal predictive value.",
                suggested_action="exclude",
            ))

    # High cardinality categorical
    if col in profile.get("categorical_columns", []) and col_info["unique"] > HIGH_CARDINALITY_THRESHOLD:
        issues.append(_issue(
            severity="warning", category="cardinality", column=col,
            description=f"Column '{col}' has {col_info['unique']} unique values",
            recommendation="High cardinality may lead to overfitting. Consider target encoding.",
            suggested_action="review",
        ))

    # ID columns
    if col in profile.get("potential_id_columns", []):
        issues.append(_issue(
            severity="warning", category="identifier", column=col,
            description=f"Column '{col}' appears to be an identifier",
            recommendation="Identifier columns should be excluded from ML features.",
            suggested_action="exclude",
        ))

    # Impossible values for age-like columns
    if col.lower() in AGE_KEYWORDS and col_info["dtype"] in ["int64", "float64"]:
        min_val = col_info.get("min")
        if min_val is not None and min_val < 0:
            issues.append(_issue(
                severity="critical", category="impossible_values", column=col,
                description=f"Column '{col}' contains negative values",
                recommendation="Age cannot be negative. Replace with NaN and impute.",
                suggested_action="apply",
                action_params={"fix": "replace_negative"},
            ))
        max_val = col_info.get("max")
        if max_val is not None and max_val > 120:
            issues.append(_issue(
                severity="warning", category="impossible_values", column=col,
                description=f"Column '{col}' has values > 120",
                recommendation="Values above 120 are likely errors.",
                suggested_action="apply",
                action_params={"fix": "replace_outliers"},
            ))

    # Skewness for numeric columns
    if col_info["dtype"] in ["int64", "float64"] and col_info.get("std") and col_info["std"] > 0:
        series = df[col].dropna()
        if len(series) > 0:
            skewness = series.skew()
            if abs(skewness) > SKEWNESS_THRESHOLD:
                issues.append(_issue(
                    severity="info", category="skewness", column=col,
                    description=f"Column '{col}' is highly skewed (skewness={skewness:.2f})",
                    recommendation="Consider log transformation.",
                    suggested_action="apply",
                    action_params={"transform": "log"},
                ))


def _issue(severity: str, category: str, column: str, description: str,
           recommendation: str, suggested_action: str,
           action_params: dict = None) -> Dict[str, Any]:
    """Create a quality issue dict."""
    issue: Dict[str, Any] = {
        "severity": severity,
        "category": category,
        "column": column,
        "description": description,
        "recommendation": recommendation,
        "suggested_action": suggested_action,
    }
    if action_params:
        issue["action_params"] = action_params
    return issue
