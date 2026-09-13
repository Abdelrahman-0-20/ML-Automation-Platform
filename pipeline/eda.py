"""EDA & visualization functions for the ML Automation Platform."""

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px


def create_histogram(df: pd.DataFrame, column: str) -> Any:
    """Create histogram for a numerical column."""
    return px.histogram(df, x=column, nbins=30, title=f"Distribution of {column}")


def create_boxplot(df: pd.DataFrame, column: str) -> Any:
    """Create boxplot for a column."""
    return px.box(df, y=column, title=f"Boxplot of {column}")


def create_bar_chart(df: pd.DataFrame, column: str) -> Any:
    """Create bar chart for a categorical column."""
    value_counts = df[column].value_counts().head(20)
    return px.bar(
        x=value_counts.index.astype(str), y=value_counts.values,
        labels={"x": column, "y": "Count"}, title=f"Distribution of {column}",
    )


def create_correlation_heatmap(df: pd.DataFrame) -> Optional[Any]:
    """Create correlation heatmap for numerical columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2:
        return None

    corr = numeric_df.corr()

    # Limit columns for readability
    if len(corr.columns) > 20:
        corr = corr.sample(20, axis=0, random_state=42)
        corr = corr.sample(20, axis=1, random_state=42)

    fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu")
    fig.update_layout(title="Correlation Heatmap", height=800)
    return fig


def create_pairplot(df: pd.DataFrame, columns: List[str], target: Optional[str] = None) -> Any:
    """Create a scatter matrix pairplot."""
    plot_kwargs = {"dimensions": columns, "labels": {col: col for col in columns}}
    if target and target in df.columns:
        plot_kwargs["color"] = target
    return px.scatter_matrix(df, **plot_kwargs)


def create_target_analysis(df: pd.DataFrame, target_column: str, problem_type: str) -> Tuple:
    """Create target variable visualizations. Returns (fig1, fig2, is_imbalanced, extra_info)."""
    if problem_type == "classification":
        return _classification_target_analysis(df, target_column)
    return _regression_target_analysis(df, target_column)


def _classification_target_analysis(df: pd.DataFrame, target_column: str) -> Tuple:
    """Classification target analysis."""
    value_counts = df[target_column].value_counts()

    fig1 = px.bar(
        x=value_counts.index.astype(str), y=value_counts.values,
        labels={"x": "Class", "y": "Count"}, title="Class Distribution",
        color=value_counts.index.astype(str),
    )

    total = value_counts.sum()
    imbalance_ratio = value_counts.max() / value_counts.min() if value_counts.min() > 0 else float("inf")
    is_imbalanced = imbalance_ratio > 3

    fig2 = px.pie(
        values=value_counts.values, names=value_counts.index.astype(str),
        title=f"Class Proportions ({'Imbalanced' if is_imbalanced else 'Balanced'})",
    )

    return fig1, fig2, is_imbalanced, value_counts.to_dict()


def _regression_target_analysis(df: pd.DataFrame, target_column: str) -> Tuple:
    """Regression target analysis."""
    series = df[target_column].dropna()

    fig1 = px.histogram(
        series, nbins=30, title="Target Distribution",
        labels={"value": target_column, "count": "Frequency"},
    )

    stats = {
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
        "skewness": float(series.skew()),
    }

    fig2 = px.box(series, title="Target Boxplot")

    return fig1, fig2, False, stats
