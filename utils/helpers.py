"""General utility helpers used across the platform."""

import time
from typing import Any, Callable, Optional

import streamlit as st


def safe_call(func: Callable, *args, fallback: Any = None, error_msg: str = "", **kwargs) -> Any:
    """Call a function safely with error handling and a fallback value."""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        if error_msg:
            st.warning(f"{error_msg}: {e}")
        return fallback


def format_number(value: Any, prefix: str = "") -> str:
    """Format a number with commas for display."""
    try:
        return f"{prefix}{float(value):,}"
    except (TypeError, ValueError):
        return f"{prefix}{value}"


def format_pct(value: float, decimals: int = 2) -> str:
    """Format a percentage value."""
    return f"{value:.{decimals}f}%"


def timing_decorator(func: Callable) -> Callable:
    """Decorator that logs execution time to session state."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        return result, elapsed
    return wrapper


def get_session_state(key: str, default: Any = None) -> Any:
    """Safely get a value from session state."""
    return getattr(st.session_state, key, default)


def set_session_state(**kwargs: Any) -> None:
    """Set multiple values in session state at once."""
    for key, value in kwargs.items():
        setattr(st.session_state, key, value)


def reset_session_state(*keys: str) -> None:
    """Reset specific session state keys."""
    for key in keys:
        if hasattr(st.session_state, key):
            delattr(st.session_state, key)


def reset_all_session_state() -> None:
    """Reset all ML pipeline session state keys."""
    keys = [
        "data", "profile", "issues", "target_column", "problem_type",
        "model_results", "cleaned_data", "engineered_data",
        "explanations", "bi_results", "step",
    ]
    for key in keys:
        if hasattr(st.session_state, key):
            delattr(st.session_state, key)


def classify_problem_type(target_series: "pd.Series") -> str:
    """Classify whether a target column is regression or classification."""
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(target_series):
        return "classification"
    if target_series.nunique() > 20:
        return "regression"
    return "classification"


def detect_potential_targets(df: "pd.DataFrame") -> list:
    """Auto-detect potential target columns based on name patterns."""
    targets = []
    for col in df.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in ["target", "target_variable", "label", "y", "output",
                                           "class", "churn", "purchase", "sales", "revenue", "price"]):
            targets.append(col)
    return targets


def detect_id_columns(df: "pd.DataFrame") -> list:
    """Detect potential ID/identifier columns."""
    candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key"]):
            if df[col].nunique() > len(df) * 0.95:
                candidates.append(col)
    return candidates
