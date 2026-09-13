"""ML Automation Platform - Complete Fixed Application."""

import json
import time
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import KNNImputer
from sklearn.linear_model import (
    ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge,
)
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────
st.set_page_config(
    page_title="ML Automation Platform",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────
PAGES = [
    "Data Upload", "Data Quality", "Data Cleaning",
    "EDA & Visualization", "Feature Engineering",
    "ML Pipeline", "Hyperparameter Tuning",
    "Explainability", "Predictions",
    "Business Intelligence", "Reports",
]
EXAMPLE_DATASETS = [
    "Customer Churn Prediction", "Iris Classification",
    "Breast Cancer", "Housing Prices", "Wine Quality",
]
TARGET_KEYWORDS = [
    "target", "target_variable", "label", "y", "output",
    "class", "churn", "purchase", "sales", "revenue", "price",
]
AGE_KEYWORDS = ["age", "years", "old"]
SHAP_MAX_SAMPLES = 100
CORR_HEATMAP_MAX_COLS = 20
FEATURE_SELECTION_TOP_K = 20
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 5
RISK_HIGH_THRESHOLD = 0.7
RISK_MEDIUM_THRESHOLD = 0.4


# ──────────────────────────────────────────
# DATA INGESTION
# ──────────────────────────────────────────
def load_csv(file):
    try:
        return pd.read_csv(file)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None

def load_excel(file):
    try:
        return pd.read_excel(file)
    except Exception as e:
        st.error(f"Error loading Excel: {e}")
        return None

def load_json(file):
    try:
        content = file.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        data = json.loads(content)
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, list):
                    return pd.DataFrame(value)
            return pd.DataFrame([data])
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading JSON: {e}")
        return None

def load_parquet(file):
    try:
        return pd.read_parquet(file)
    except Exception as e:
        st.error(f"Error loading Parquet: {e}")
        return None

def load_file(uploaded_file):
    ext = uploaded_file.name.split(".")[-1].lower()
    loaders = {"csv": load_csv, "xlsx": load_excel, "xls": load_excel,
               "json": load_json, "parquet": load_parquet}
    loader = loaders.get(ext)
    if loader is None:
        st.error(f"Unsupported file type: {ext}")
        return None
    return loader(uploaded_file)


def get_example_dataset(name: str) -> pd.DataFrame:
    from sklearn.datasets import load_breast_cancer, load_iris, fetch_openml

    if name == "Customer Churn Prediction":
        return _customer_churn()
    if name == "Iris Classification":
        return _iris()
    if name == "Breast Cancer":
        return _breast_cancer()
    if name == "Housing Prices":
        return _housing()
    if name == "Wine Quality":
        return _wine()
    return pd.DataFrame()


def _customer_churn() -> pd.DataFrame:
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "age": np.random.randint(18, 70, n),
        "tenure_months": np.random.randint(1, 72, n),
        "monthly_charges": np.random.uniform(20, 120, n),
        "total_charges": np.random.uniform(100, 8000, n),
        "contract_type": np.random.choice(["Month-to-month", "One-year", "Two-year"], n),
        "payment_method": np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
        "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "online_security": np.random.choice(["Yes", "No", "No internet service"], n),
        "tech_support": np.random.choice(["Yes", "No", "No internet service"], n),
        "streaming_tv": np.random.choice(["Yes", "No", "No internet service"], n),
        "streaming_movies": np.random.choice(["Yes", "No", "No internet service"], n),
        "num_support_tickets": np.random.poisson(2, n),
        "avg_monthly_usage_gb": np.random.exponential(50, n),
        "churn": np.zeros(n, dtype=int),
    })
    churn_prob = (
        0.1 + 0.2 * (df["contract_type"] == "Month-to-month").astype(float)
        + 0.15 * (df["num_support_tickets"] > 3).astype(float)
        + 0.1 * (df["age"] < 25).astype(float)
        - 0.15 * (df["tenure_months"] > 24).astype(float)
        + 0.1 * (df["monthly_charges"] > 80).astype(float)
    )
    df["churn"] = (np.random.random(n) < churn_prob).astype(int)
    return df


def _iris() -> pd.DataFrame:
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df["species"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df


def _breast_cancer() -> pd.DataFrame:
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    return df


def _housing() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml
    try:
        housing = fetch_openml("house_prices", version=1, as_frame=True, parser="auto")
        df = housing.frame
        if len(df) > 5000:
            df = df.sample(5000, random_state=42)
        if "SalePrice" in df.columns:
            df["SalePrice"] = df["SalePrice"].astype(float)
        return df
    except Exception:
        return _synthetic_housing()


def _synthetic_housing() -> pd.DataFrame:
    np.random.seed(42)
    n = 1000
    return pd.DataFrame({
        "CRIM": np.random.exponential(1, n), "ZN": np.random.uniform(0, 100, n),
        "INDUS": np.random.uniform(0, 20, n), "CHAS": np.random.choice([0, 1], n),
        "NOX": np.random.uniform(0.3, 0.8, n), "RM": np.random.normal(6, 1, n),
        "AGE": np.random.uniform(0, 100, n), "DIS": np.random.uniform(1, 10, n),
        "RAD": np.random.randint(1, 25, n), "TAX": np.random.uniform(100, 800, n),
        "PTRATIO": np.random.uniform(10, 22, n), "B": np.random.uniform(-100, 400, n),
        "LSTAT": np.random.uniform(1, 30, n), "MEDV": np.random.normal(25, 8, n),
    })


def _wine() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml
    try:
        wine = fetch_openml("wine_quality", version=1, as_frame=True, parser="auto")
        df = wine.frame
        if "quality" in df.columns:
            df["quality"] = df["quality"].astype(int)
        return df
    except Exception:
        return _synthetic_wine()


def _synthetic_wine() -> pd.DataFrame:
    np.random.seed(42)
    n = 1000
    return pd.DataFrame({
        "fixed_acidity": np.random.uniform(3, 15, n),
        "volatile_acidity": np.random.uniform(0.1, 1.5, n),
        "citric_acid": np.random.uniform(0, 1, n),
        "residual_sugar": np.random.uniform(0.5, 15, n),
        "chlorides": np.random.uniform(0.01, 0.5, n),
        "free_sulfur_dioxide": np.random.uniform(1, 70, n),
        "total_sulfur_dioxide": np.random.uniform(5, 200, n),
        "density": np.random.uniform(0.99, 1.01, n),
        "pH": np.random.uniform(2.8, 4, n),
        "sulphates": np.random.uniform(0.2, 2, n),
        "alcohol": np.random.uniform(8, 15, n),
        "quality": np.random.randint(3, 9, n),
    })


# ──────────────────────────────────────────
# DATA PROFILING
# ──────────────────────────────────────────
def profile_data(df: pd.DataFrame) -> Dict[str, Any]:
    profile = {
        "rows": len(df), "columns": len(df.columns),
        "numerical_columns": [], "categorical_columns": [], "datetime_columns": [],
        "missing_summary": {}, "missing_percentage": 0.0,
        "duplicates": 0, "column_profiles": {},
        "potential_id_columns": [], "constant_columns": [],
        "near_constant_columns": [], "high_cardinality_columns": [],
    }
    profile["numerical_columns"] = df.select_dtypes(include=[np.number]).columns.tolist()
    profile["categorical_columns"] = df.select_dtypes(include=["object", "category"]).columns.tolist()
    profile["datetime_columns"] = df.select_dtypes(include=["datetime"]).columns.tolist()

    missing = df.isnull().sum()
    profile["missing_summary"] = missing[missing > 0].to_dict() if missing.any() else {}
    profile["missing_percentage"] = round(missing.sum() / (df.shape[0] * df.shape[1]) * 100, 2)
    profile["duplicates"] = int(df.duplicated().sum())

    for col in df.columns:
        col_info = {
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isnull().sum()),
            "missing_pct": round(df[col].isnull().sum() / len(df) * 100, 2),
            "unique": int(df[col].nunique()),
            "unique_pct": round(df[col].nunique() / len(df) * 100, 2),
        }
        if col in profile["numerical_columns"]:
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
            col_info["top_values"] = [{"value": str(v), "count": int(c)} for v, c in top_vals.items()]
        profile["column_profiles"][col] = col_info

    for col in df.columns:
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key"]):
            if df[col].nunique() > len(df) * 0.95:
                profile["potential_id_columns"].append(col)

    for col in df.columns:
        uc = df[col].nunique()
        if uc <= 1:
            profile["constant_columns"].append(col)
        elif uc == 2:
            mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100
            if mode_pct > 95:
                profile["near_constant_columns"].append(col)

    for col in profile["categorical_columns"]:
        if df[col].nunique() > 50:
            profile["high_cardinality_columns"].append({"column": col, "unique_count": int(df[col].nunique())})

    return profile


# ──────────────────────────────────────────
# DATA QUALITY
# ──────────────────────────────────────────
def analyze_data_quality(df: pd.DataFrame, profile: Dict) -> List[Dict[str, Any]]:
    issues = []
    if profile["missing_percentage"] > 10:
        issues.append({
            "severity": "warning", "category": "missing_values", "column": None,
            "description": f"High overall missing rate: {profile['missing_percentage']}%",
            "recommendation": "Consider data collection improvements or robust imputation strategies.",
            "suggested_action": "review",
        })

    for col, col_info in profile["column_profiles"].items():
        if col_info["missing_pct"] > 50:
            issues.append({"severity": "critical", "category": "missing_values", "column": col,
                "description": f"Column '{col}' has {col_info['missing_pct']}% missing values",
                "recommendation": "Consider dropping this column or using advanced imputation.",
                "suggested_action": "exclude"})
        elif col_info["missing_pct"] > 20:
            method = "median" if col_info["dtype"] in ["int64", "float64"] else "mode"
            issues.append({"severity": "warning", "category": "missing_values", "column": col,
                "description": f"Column '{col}' has {col_info['missing_pct']}% missing values",
                "recommendation": "Consider imputation. Median for numeric, mode for categorical.",
                "suggested_action": "apply", "action_params": {"method": method}})
        elif col_info["missing_pct"] > 5:
            issues.append({"severity": "info", "category": "missing_values", "column": col,
                "description": f"Column '{col}' has {col_info['missing_pct']}% missing values",
                "recommendation": "Minor missing values can be handled with simple imputation.",
                "suggested_action": "ignore"})

        if col_info["unique"] <= 1:
            issues.append({"severity": "warning", "category": "constant_column", "column": col,
                "description": f"Column '{col}' is constant",
                "recommendation": "Constant columns provide no predictive value. Consider excluding.",
                "suggested_action": "exclude"})

        if (col_info["unique"] == 2 and col_info["unique_pct"] < 5
                and col in profile["categorical_columns"]):
            mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100 if len(df[col].value_counts()) > 0 else 0
            if mode_pct > 95:
                issues.append({"severity": "warning", "category": "near_constant", "column": col,
                    "description": f"Column '{col}' is nearly constant ({mode_pct:.1f}%)",
                    "recommendation": "Near-constant columns provide minimal predictive value.",
                    "suggested_action": "exclude"})

        if col in profile["categorical_columns"] and col_info["unique"] > 50:
            issues.append({"severity": "warning", "category": "cardinality", "column": col,
                "description": f"Column '{col}' has {col_info['unique']} unique values",
                "recommendation": "High cardinality may lead to overfitting. Consider target encoding.",
                "suggested_action": "review"})

        if col in profile["potential_id_columns"]:
            issues.append({"severity": "warning", "category": "identifier", "column": col,
                "description": f"Column '{col}' appears to be an identifier",
                "recommendation": "Identifier columns should be excluded from ML features.",
                "suggested_action": "exclude"})

        if col.lower() in AGE_KEYWORDS and col_info["dtype"] in ["int64", "float64"]:
            min_val = col_info.get("min")
            if min_val is not None and min_val < 0:
                issues.append({"severity": "critical", "category": "impossible_values", "column": col,
                    "description": f"Column '{col}' contains negative values",
                    "recommendation": "Age cannot be negative. Replace with NaN and impute.",
                    "suggested_action": "apply", "action_params": {"fix": "replace_negative"}})
            max_val = col_info.get("max")
            if max_val is not None and max_val > 120:
                issues.append({"severity": "warning", "category": "impossible_values", "column": col,
                    "description": f"Column '{col}' has values > 120",
                    "recommendation": "Values above 120 are likely errors.",
                    "suggested_action": "apply", "action_params": {"fix": "replace_outliers"}})

        if col_info["dtype"] in ["int64", "float64"] and col_info.get("std") and col_info["std"] > 0:
            series = df[col].dropna()
            if len(series) > 0:
                skewness = series.skew()
                if abs(skewness) > 3:
                    issues.append({"severity": "info", "category": "skewness", "column": col,
                        "description": f"Column '{col}' is highly skewed (skewness={skewness:.2f})",
                        "recommendation": "Consider log transformation.",
                        "suggested_action": "apply", "action_params": {"transform": "log"}})

    if profile["duplicates"] > 0:
        dup_pct = (profile["duplicates"] / len(df)) * 100
        issues.append({"severity": "warning" if dup_pct < 5 else "critical", "category": "duplicates",
            "column": None,
            "description": f"Found {profile['duplicates']} duplicate rows ({dup_pct:.2f}%)",
            "recommendation": "Remove duplicates to avoid biasing the model.",
            "suggested_action": "apply"})

    return issues


# ──────────────────────────────────────────
# DATA CLEANING
# ──────────────────────────────────────────
def impute_column(df: pd.DataFrame, col: str, method: str) -> pd.DataFrame:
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
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import KNNImputer
            imputer = KNNImputer(n_neighbors=5)
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    elif method == "iterative":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
            imputer = IterativeImputer(max_iter=10, random_state=42)
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    return df


def handle_outliers(df: pd.DataFrame, col: str, method: str = "keep") -> pd.DataFrame:
    df = df.copy()
    series = df[col].dropna()
    if len(series) == 0 or method == "keep":
        return df
    if method == "remove":
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]
    elif method == "cap":
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
    elif method == "winsorize":
        df[col] = df[col].clip(lower=df[col].quantile(0.01), upper=df[col].quantile(0.99))
    return df


def clean_data(df: pd.DataFrame, issues: List[Dict[str, Any]], auto_apply: bool = False):
    df = df.copy()
    applied_actions = []
    for issue in issues:
        if not auto_apply and issue["suggested_action"] not in ["apply", "exclude"]:
            continue
        col = issue.get("column")
        if issue["suggested_action"] == "exclude" and col and col in df.columns:
            df = df.drop(columns=[col])
            applied_actions.append(f"Excluded column: {col}")
        elif issue["suggested_action"] == "apply" and col:
            params = issue.get("action_params", {})
            if issue["category"] == "missing_values":
                method = params.get("method", "median")
                df = impute_column(df, col, method)
                applied_actions.append(f"Imputed {col} using {method}")
            elif issue["category"] == "duplicates":
                initial_len = len(df)
                df = df.drop_duplicates()
                applied_actions.append(f"Removed {initial_len - len(df)} duplicates")
            elif issue["category"] == "impossible_values":
                fix = params.get("fix")
                if fix == "replace_negative":
                    df.loc[df[col] < 0, col] = np.nan
                    df[col] = df[col].fillna(df[col].median())
                    applied_actions.append(f"Replaced negative values in {col}")
                elif fix == "replace_outliers":
                    df.loc[df[col] > 120, col] = np.nan
                    df[col] = df[col].fillna(df[col].median())
                    applied_actions.append(f"Replaced outlier values in {col}")
            elif issue["category"] == "skewness" and params.get("transform") == "log":
                if (df[col] > 0).all():
                    df[f"{col}_log"] = np.log(df[col])
                    applied_actions.append(f"Created log transform for {col}")
    return df, applied_actions


# ──────────────────────────────────────────
# EDA & VISUALIZATION
# ──────────────────────────────────────────
def create_histogram(df, column):
    return px.histogram(df, x=column, nbins=30, title=f"Distribution of {column}")

def create_boxplot(df, column):
    return px.box(df, y=column, title=f"Boxplot of {column}")

def create_bar_chart(df, column):
    vc = df[column].value_counts().head(20)
    return px.bar(x=vc.index.astype(str), y=vc.values, labels={"x": column, "y": "Count"}, title=f"Distribution of {column}")

def create_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2:
        return None
    corr = numeric_df.corr()
    if len(corr.columns) > CORR_HEATMAP_MAX_COLS:
        corr = corr.sample(CORR_HEATMAP_MAX_COLS, axis=0, random_state=42)
        corr = corr.sample(CORR_HEATMAP_MAX_COLS, axis=1, random_state=42)
    fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu")
    fig.update_layout(title="Correlation Heatmap", height=800)
    return fig

def create_pairplot(df, columns, target=None):
    kwargs = {"dimensions": columns, "labels": {c: c for c in columns}}
    if target and target in df.columns:
        kwargs["color"] = target
    return px.scatter_matrix(df, **kwargs)


def create_target_analysis(df, target_column, problem_type):
    if problem_type == "classification":
        return _classification_target_analysis(df, target_column)
    return _regression_target_analysis(df, target_column)


def _classification_target_analysis(df, target_column):
    vc = df[target_column].value_counts()
    fig1 = px.bar(x=vc.index.astype(str), y=vc.values, labels={"x": "Class", "y": "Count"},
                  title="Class Distribution", color=vc.index.astype(str))
    total = vc.sum()
    imbalance_ratio = vc.max() / vc.min() if vc.min() > 0 else float("inf")
    is_imbalanced = imbalance_ratio > 3
    fig2 = px.pie(values=vc.values, names=vc.index.astype(str),
                  title=f"Class Proportions ({'Imbalanced' if is_imbalanced else 'Balanced'})")
    return fig1, fig2, is_imbalanced, vc.to_dict()


def _regression_target_analysis(df, target_column):
    series = df[target_column].dropna()
    fig1 = px.histogram(series, nbins=30, title="Target Distribution",
                        labels={"value": target_column, "count": "Frequency"})
    stats = {"mean": float(series.mean()), "median": float(series.median()),
             "std": float(series.std()), "min": float(series.min()),
             "max": float(series.max()), "skewness": float(series.skew())}
    fig2 = px.box(series, title="Target Boxplot")
    return fig1, fig2, False, stats


# ──────────────────────────────────────────
# FEATURE ENGINEERING
# ──────────────────────────────────────────
def engineer_features(df, problem_type, target_column=None):
    from sklearn.feature_selection import SelectKBest, f_classif, f_regression
    from sklearn.preprocessing import LabelEncoder

    df_eng = df.copy()
    features_created = []
    features_removed = []

    # Datetime features
    for col in df_eng.select_dtypes(include=["datetime"]).columns:
        s = df_eng[col]
        for suf, acc in [("_year", "dt.year"), ("_month", "dt.month"),
                          ("_day_of_week", "dt.dayofweek"), ("_quarter", "dt.quarter"),
                          ("_day_of_year", "dt.dayofyear")]:
            df_eng[f"{col}{suf}"] = getattr(s, acc.split(".")[1])
            features_created.append(f"{col}{suf}")
        if s.dt.hour.nunique() > 1:
            df_eng[f"{col}_hour"] = s.dt.hour
            features_created.append(f"{col}_hour")
        df_eng[f"{col}_is_weekend"] = (s.dt.dayofweek >= 5).astype(int)
        features_created.append(f"{col}_is_weekend")
        df_eng[f"{col}_week_of_year"] = s.dt.isocalendar().week.astype(int)
        features_created.append(f"{col}_week_of_year")

    # Text features
    for col in df_eng.select_dtypes(include=["object"]).columns:
        col_lower = col.lower()
        if any(t in col_lower for t in ["id", "identifier", "uuid", "guid", "key", "code"]):
            continue
        series = df_eng[col].fillna("")
        avg_len = series.str.len().mean()
        if avg_len > 5 and series.str.match(r"^[A-Za-z\s]+$", na=False).mean() < 0.8:
            continue
        df_eng[f"{col}_char_count"] = series.str.len()
        features_created.append(f"{col}_char_count")
        df_eng[f"{col}_word_count"] = series.str.split().str.len()
        features_created.append(f"{col}_word_count")
        df_eng[f"{col}_avg_word_length"] = series.str.split().apply(
            lambda x: np.mean([len(w) for w in x]) if len(x) > 0 else 0)
        features_created.append(f"{col}_avg_word_length")
        df_eng = df_eng.drop(columns=[col])
        features_removed.append(col)

    # Numerical transformations
    numeric_cols = df_eng.select_dtypes(include=[np.number]).columns.tolist()
    if target_column and target_column in numeric_cols:
        numeric_cols.remove(target_column)
    for col in numeric_cols:
        series = df_eng[col].dropna()
        if len(series) > 0 and (series > 0).all():
            if abs(series.skew()) > 2:
                df_eng[f"{col}_log"] = np.log(df_eng[col])
                features_created.append(f"{col}_log")

    # Categorical encoding
    for col in df_eng.select_dtypes(include=["object", "category"]).columns.tolist():
        n_unique = df_eng[col].nunique()
        if n_unique > 50 and target_column is None:
            continue
        if n_unique <= 10:
            le = LabelEncoder()
            df_eng[f"{col}_encoded"] = le.fit_transform(df_eng[col].fillna("Missing").astype(str))
            features_created.append(f"{col}_encoded")
            df_eng = df_eng.drop(columns=[col])
            features_removed.append(col)
        else:
            df_eng = pd.get_dummies(df_eng, columns=[col], prefix=col, drop_first=True)
            features_removed.append(col)

    # Feature selection
    if target_column and target_column in df_eng.columns:
        y = df_eng[target_column]
        feature_cols = [c for c in df_eng.columns if c != target_column]
        numeric_features = df_eng[feature_cols].select_dtypes(include=[np.number])
        if len(numeric_features.columns) > 0:
            X_num = numeric_features.fillna(numeric_features.median())
            k = min(FEATURE_SELECTION_TOP_K, len(X_num.columns))
            selector = SelectKBest(f_classif if problem_type != "regression" else f_regression, k=k)
            try:
                selector.fit(X_num, y)
                mask = selector.get_support()
                selected = X_num.columns[mask].tolist()
                non_numeric = [c for c in feature_cols if c not in selected]
                cols_to_keep = selected + non_numeric
                if target_column in df_eng.columns:
                    cols_to_keep.append(target_column)
                df_eng = df_eng[cols_to_keep]
            except Exception:
                pass

    return {
        "df": df_eng, "features_created": features_created,
        "features_removed": features_removed,
        "original_columns": list(df.columns),
        "engineered_columns": list(df_eng.columns),
        "feature_count_original": len(df.columns),
        "feature_count_engineered": len(df_eng.columns),
    }


# ──────────────────────────────────────────
# ML MODELING
# ──────────────────────────────────────────
def train_models(df, target_column, problem_type, test_size=DEFAULT_TEST_SIZE, cv_folds=DEFAULT_CV_FOLDS):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401

    X = df.drop(columns=[target_column])
    y = df[target_column]

    for col in X.columns:
        if X[col].isnull().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode().iloc[0] if len(X[col].mode()) > 0 else "Unknown")

    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    if problem_type == "classification" and not pd.api.types.is_numeric_dtype(y):
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))

    stratify = y if problem_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = _build_model_list(problem_type)
    results = []
    for name, model in models:
        results.append(_train_single_model(name, model, X_train_scaled, y_train,
                                           X_test_scaled, y_test, problem_type, cv_folds))

    return {
        "results": results, "problem_type": problem_type,
        "target_column": target_column, "feature_columns": X.columns.tolist(),
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "scaler": scaler,
    }


def _build_model_list(problem_type):
    from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression,
                                       LogisticRegression, Ridge)
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                                   GradientBoostingClassifier, GradientBoostingRegressor,
                                   HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                   RandomForestClassifier, RandomForestRegressor)
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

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

    # Optional models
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

    return models


def _train_single_model(name, model, X_train_scaled, y_train, X_test_scaled, y_test, problem_type, cv_folds):
    start_time = time.time()
    try:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        result = {"name": name, "is_trained": True, "model": model, "training_time": round(time.time() - start_time, 2)}

        if problem_type == "regression":
            result.update({
                "MAE": round(mean_absolute_error(y_test, y_pred), 4),
                "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
                "R2": round(r2_score(y_test, y_pred), 4),
            })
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
            result["feature_names"] = (X_train_scaled.columns.tolist() if hasattr(X_train_scaled, "columns")
                                       else [f"feature_{i}" for i in range(X_train_scaled.shape[1])])
        return result
    except Exception as e:
        return {"name": name, "is_trained": False, "error": str(e)}


def get_best_model(results):
    trained = [r for r in results["results"] if r.get("is_trained")]
    if not trained:
        return None
    if results["problem_type"] == "regression":
        return max(trained, key=lambda x: x.get("R2", 0))
    return max(trained, key=lambda x: x.get("F1", 0))


def get_best_model_index(results):
    trained = [r for r in results["results"] if r.get("is_trained")]
    if not trained:
        return -1
    if results["problem_type"] == "regression":
        best = max(trained, key=lambda x: x.get("R2", 0))
    else:
        best = max(trained, key=lambda x: x.get("F1", 0))
    return next(i for i, r in enumerate(results["results"]) if r["name"] == best["name"])


# ──────────────────────────────────────────
# EXPLAINABILITY
# ──────────────────────────────────────────
def generate_explanations(model_data, model_index):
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
        else [f"feature_{i}" for i in range(X_train.shape[1])])

    X_test_scaled = scaler.transform(X_test)
    explanations = {}

    # Feature importance
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_df = pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values("importance", ascending=False)
        explanations["feature_importance"] = importance_df
        explanations["top_features"] = importance_df.head(10).to_dict("records")

    # SHAP
    try:
        import shap
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.KernelExplainer(model.predict, X_train[:100])
        shap_values = explainer.shap_values(X_test_scaled[:SHAP_MAX_SAMPLES])
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        explanations["shap_values"] = shap_values
        explanations["shap_summary"] = {
            "mean_abs_shap": np.abs(shap_values).mean(axis=0).tolist(),
            "features": feature_names,
        }
        shap_importance = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({"feature": feature_names, "shap_importance": shap_importance}).sort_values("shap_importance", ascending=False)
        explanations["shap_ranking"] = shap_df.to_dict("records")
    except Exception as e:
        explanations["shap_error"] = str(e)

    # Permutation importance
    try:
        from sklearn.inspection import permutation_importance
        perm_result = permutation_importance(model, X_test_scaled, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        perm_df = pd.DataFrame({
            "feature": feature_names,
            "importance_mean": perm_result.importances_mean,
            "importance_std": perm_result.importances_std,
        }).sort_values("importance_mean", ascending=False)
        explanations["permutation_importance"] = perm_df.to_dict("records")
    except Exception as e:
        explanations["permutation_error"] = str(e)

    return explanations


# ──────────────────────────────────────────
# PREDICTIONS
# ──────────────────────────────────────────
def predict_single(model_data, input_data):
    model_info = get_best_model(model_data)
    if model_info is None:
        return {"error": "No trained model available"}

    model = model_info["model"]
    scaler = model_info["scaler"]
    feature_names = model_data["feature_columns"]

    input_df = pd.DataFrame([input_data])
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_names]
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    result = {"prediction": float(prediction) if isinstance(prediction, (np.integer, np.floating)) else prediction}

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_scaled)[0]
        if len(proba) == 2:
            result["probability"] = float(max(proba))
            result["class_probabilities"] = {"class_0": float(proba[0]), "class_1": float(proba[1])}
            risk_prob = max(proba)
            if risk_prob >= RISK_HIGH_THRESHOLD:
                result["risk_category"] = "HIGH"
            elif risk_prob >= RISK_MEDIUM_THRESHOLD:
                result["risk_category"] = "MEDIUM"
            else:
                result["risk_category"] = "LOW"
        else:
            result["probabilities"] = {f"class_{i}": float(p) for i, p in enumerate(proba)}
            result["predicted_class"] = int(np.argmax(proba))

    return result


def predict_batch(model_data, batch_df):
    model_info = get_best_model(model_data)
    if model_info is None:
        batch_df["prediction"] = None
        return batch_df

    model = model_info["model"]
    scaler = model_info["scaler"]
    feature_names = model_data["feature_columns"]

    batch_proc = batch_df.copy()
    for col in feature_names:
        if col not in batch_proc.columns:
            batch_proc[col] = 0
    batch_proc = batch_proc[feature_names]

    for col in batch_proc.columns:
        if batch_proc[col].isnull().any():
            if pd.api.types.is_numeric_dtype(batch_proc[col]):
                batch_proc[col] = batch_proc[col].fillna(batch_proc[col].median())
            else:
                batch_proc[col] = batch_proc[col].fillna("Unknown")

    for col in batch_proc.columns:
        if not pd.api.types.is_numeric_dtype(batch_proc[col]):
            le = LabelEncoder()
            batch_proc[col] = le.fit_transform(batch_proc[col].astype(str))

    batch_scaled = scaler.transform(batch_proc)
    predictions = model.predict(batch_scaled)

    result_df = batch_df.copy()
    result_df["prediction"] = predictions

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch_scaled)
        if len(probas[0]) == 2:
            result_df["probability"] = probas[:, 1]
            result_df["risk_category"] = result_df["probability"].apply(
                lambda x: "HIGH" if x >= RISK_HIGH_THRESHOLD else ("MEDIUM" if x >= RISK_MEDIUM_THRESHOLD else "LOW"))

    return result_df


# ──────────────────────────────────────────
# BUSINESS INTELLIGENCE
# ──────────────────────────────────────────
def generate_business_insights(df, target_column, problem_type, model_results):
    insights = []
    recommendations = []

    # Target distribution
    target = df[target_column]
    if problem_type == "classification":
        vc = target.value_counts()
        total = len(target)
        for cls, count in vc.items():
            pct = (count / total) * 100
            insights.append({
                "title": f"Class '{cls}' Distribution",
                "description": f"Class '{cls}' represents {pct:.1f}% of the data ({count} samples)",
                "evidence": [f"Count: {count}", f"Percentage: {pct:.1f}%"],
                "priority": "high" if pct < 10 else "medium",
                "category": "distribution",
            })
        if len(vc) > 1:
            imbalance_ratio = vc.max() / vc.min()
            if imbalance_ratio > 3:
                recommendations.append({
                    "title": "Address Class Imbalance",
                    "description": f"Significant class imbalance detected (ratio: {imbalance_ratio:.1f}:1). Consider SMOTE, class weights, or stratified sampling.",
                    "evidence": [f"Majority class: {vc.index[0]} ({vc.iloc[0]})",
                                 f"Minority class: {vc.index[-1]} ({vc.iloc[-1]})",
                                 f"Ratio: {imbalance_ratio:.1f}:1"],
                    "impact": "high", "effort": "medium", "category": "data_quality",
                })
    else:
        stats = {"mean": float(target.mean()), "median": float(target.median()),
                 "std": float(target.std()), "min": float(target.min()), "max": float(target.max())}
        insights.append({
            "title": "Target Variable Statistics",
            "description": f"Target variable statistics: Mean={stats['mean']:.2f}, Median={stats['median']:.2f}, Std={stats['std']:.2f}",
            "evidence": [f"Mean: {stats['mean']:.2f}", f"Median: {stats['median']:.2f}",
                         f"Std Dev: {stats['std']:.2f}", f"Range: {stats['min']:.2f} - {stats['max']:.2f}"],
            "priority": "medium", "category": "statistics",
        })
        if abs(target.skew()) > 2:
            insights.append({
                "title": "Target Variable Skewness",
                "description": f"Target variable is highly skewed ({target.skew():.2f}). Consider log transformation.",
                "evidence": [f"Skewness: {target.skew():.2f}"],
                "priority": "medium", "category": "distribution",
            })

    # Model insights
    if model_results and model_results[0].get("is_trained"):
        best_model = max(model_results, key=lambda x: x.get("R2", x.get("F1", 0)))
        if problem_type == "regression":
            insights.append({
                "title": f"Best Model Performance: {best_model['name']}",
                "description": f"The best performing model is {best_model['name']} with R²={best_model['R2']:.4f}",
                "evidence": [f"R²: {best_model['R2']:.4f}", f"MAE: {best_model['MAE']:.4f}", f"RMSE: {best_model['RMSE']:.4f}"],
                "priority": "high", "category": "performance",
            })
            if best_model["R2"] < 0.5:
                recommendations.append({
                    "title": "Improve Model Performance",
                    "description": f"Current best R² is {best_model['R2']:.4f}, explaining only {best_model['R2']*100:.1f}% of variance. Consider feature engineering, more data, or different algorithms.",
                    "evidence": [f"Best R²: {best_model['R2']:.4f}"],
                    "impact": "high", "effort": "high", "category": "modeling",
                })
        else:
            insights.append({
                "title": f"Best Model Performance: {best_model['name']}",
                "description": f"The best performing model is {best_model['name']} with F1={best_model['F1']:.4f}",
                "evidence": [f"F1 Score: {best_model['F1']:.4f}", f"Accuracy: {best_model['Accuracy']:.4f}",
                             f"ROC-AUC: {best_model.get('ROC_AUC', 'N/A')}"],
                "priority": "high", "category": "performance",
            })

    # Data quality insights
    missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    if missing_pct > 5:
        insights.append({
            "title": "Data Quality Concern",
            "description": f"Dataset has {missing_pct:.1f}% missing values overall.",
            "evidence": [f"Total missing cells: {df.isnull().sum().sum()}", f"Missing percentage: {missing_pct:.1f}%"],
            "priority": "medium", "category": "data_quality",
        })
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        insights.append({
            "title": "Duplicate Records",
            "description": f"Found {duplicates} duplicate rows ({(duplicates/len(df))*100:.2f}% of data).",
            "evidence": [f"Duplicate count: {duplicates}", f"Percentage: {(duplicates/len(df))*100:.2f}%"],
            "priority": "medium", "category": "data_quality",
        })

    recommendations.append({
        "title": "Validate with Domain Experts",
        "description": "Review the findings with domain experts to ensure the insights align with business knowledge and constraints.",
        "evidence": [], "impact": "high", "effort": "low", "category": "validation",
    })

    return {
        "insights": insights, "recommendations": recommendations, "kpis": [],
        "questions": [
            "What factors most influence the target variable?",
            "Are there segments of the data with different patterns?",
            "How does the target variable change over time?",
            "What interventions might improve the target outcome?",
            "Are there any data quality issues affecting the analysis?",
        ],
    }


# ──────────────────────────────────────────
# REPORTS
# ──────────────────────────────────────────
def generate_html_report(report_data):
    title = report_data.get("title", "ML Analysis Report")
    generated_at = report_data.get("generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    dataset_name = report_data.get("dataset_name", "Unknown")

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><title>{title}</title><style>
    *{{margin:0;padding:0;box-sizing:border-box}}body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;line-height:1.6;color:#333;background:#f5f5f5}}
    .container{{max-width:1200px;margin:0 auto;padding:20px}}
    header{{background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:white;padding:40px;text-align:center;border-radius:8px;margin-bottom:30px}}
    header h1{{font-size:2.5em;margin-bottom:10px}}
    .card{{background:white;border-radius:8px;padding:25px;margin-bottom:20px;box-shadow:0 2px 4px rgba(0,0,0,0.1)}}
    .card h2{{color:#667eea;border-bottom:2px solid #667eea;padding-bottom:10px;margin-bottom:20px}}
    .metric-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:15px;margin-bottom:20px}}
    .metric-card{{background:#f8f9fa;padding:20px;border-radius:8px;text-align:center}}
    .metric-value{{font-size:2em;font-weight:bold;color:#667eea}}
    .metric-label{{color:#666;margin-top:5px}}
    table{{width:100%;border-collapse:collapse;margin-top:15px}}
    th,td{{padding:12px;text-align:left;border-bottom:1px solid #eee}}
    th{{background:#667eea;color:white}}
    tr:hover{{background:#f5f5f5}}
    .badge{{display:inline-block;padding:4px 8px;border-radius:4px;font-size:0.8em;margin-right:5px}}
    .badge-critical{{background:#dc3545;color:white}}
    .badge-warning{{background:#ffc107;color:#333}}
    .badge-info{{background:#17a2b8;color:white}}
    .insight-card{{background:#f8f9fa;padding:20px;border-radius:8px;margin-bottom:15px;border-left:4px solid #667eea}}
    .footer{{text-align:center;padding:20px;color:#666}}
    </style></head><body><div class="container">
    <header><h1>{title}</h1><p>Generated: {generated_at}</p><p>Dataset: {dataset_name}</p></header>
    """

    # Data Overview
    html += f"""<div class="card"><h2>Data Overview</h2><div class="metric-grid">
    <div class="metric-card"><div class="metric-value">{report_data.get('rows', 0):,}</div><div class="metric-label">Rows</div></div>
    <div class="metric-card"><div class="metric-value">{report_data.get('columns', 0)}</div><div class="metric-label">Columns</div></div>
    <div class="metric-card"><div class="metric-value">{report_data.get('missing_percentage', 0):.2f}%</div><div class="metric-label">Missing Values</div></div>
    <div class="metric-card"><div class="metric-value">{report_data.get('duplicates', 0):,}</div><div class="metric-label">Duplicates</div></div>
    </div></div>"""

    # Issues
    issues = report_data.get("issues", [])
    if issues:
        html += '<div class="card"><h2>Data Quality Issues</h2><table><thead><tr><th>Severity</th><th>Category</th><th>Column</th><th>Description</th><th>Recommendation</th></tr></thead><tbody>'
        for issue in issues:
            sc = f"badge-{issue['severity']}"
            html += f"<tr><td><span class=\"badge {sc}\">{issue['severity']}</span></td><td>{issue['category']}</td><td>{issue.get('column', 'Dataset')}</td><td>{issue['description']}</td><td>{issue['recommendation']}</td></tr>"
        html += '</tbody></table></div>'
    else:
        html += '<div class="card"><h2>Data Quality Issues</h2><p style="color:#28a745;">No data quality issues detected.</p></div>'

    # Column stats
    col_profiles = report_data.get("column_profiles", {})
    if col_profiles:
        html += '<div class="card"><h2>Column Statistics</h2><table><thead><tr><th>Column</th><th>Type</th><th>Missing %</th><th>Unique</th><th>Mean</th><th>Std</th></tr></thead><tbody>'
        for col, stats in col_profiles.items():
            html += f"<tr><td>{col}</td><td>{stats.get('dtype', 'Unknown')}</td><td>{stats.get('missing_pct', 0):.2f}%</td><td>{stats.get('unique', 0)}</td><td>{stats.get('mean', 'N/A')}</td><td>{stats.get('std', 'N/A')}</td></tr>"
        html += '</tbody></table></div>'

    # Model results
    model_results = report_data.get("model_results", [])
    if model_results:
        html += '<div class="card"><h2>Model Performance</h2><table><thead><tr><th>Model</th><th>R² / F1</th><th>MAE / Accuracy</th><th>RMSE / Precision</th><th>Training Time</th></tr></thead><tbody>'
        for r in model_results:
            if not r.get("is_trained"):
                continue
            pt = report_data.get("problem_type", "regression")
            if pt == "regression":
                html += f"<tr><td><strong>{r['name']}</strong></td><td>{r.get('R2', 'N/A')}</td><td>{r.get('MAE', 'N/A')}</td><td>{r.get('RMSE', 'N/A')}</td><td>{r.get('training_time', 0)}s</td></tr>"
            else:
                html += f"<tr><td><strong>{r['name']}</strong></td><td>{r.get('F1', 'N/A')}</td><td>{r.get('Accuracy', 'N/A')}</td><td>{r.get('Precision', 'N/A')}</td><td>{r.get('training_time', 0)}s</td></tr>"
        html += '</tbody></table></div>'

    # Insights
    insights = report_data.get("insights", [])
    if insights:
        html += '<div class="card"><h2>Business Insights</h2>'
        for insight in insights:
            pc = {"high": "#dc3545", "medium": "#ffc107", "low": "#28a745"}.get(insight.get("priority", "medium"), "#667eea")
            html += f'<div class="insight-card" style="border-left-color:{pc}"><h3>{insight["title"]}</h3><p>{insight["description"]}</p>'
            if insight.get("evidence"):
                html += '<div class="evidence"><strong>Evidence:</strong><br>' + "<br>".join(insight["evidence"]) + "</div>"
            html += "</div>"
        html += '</div>'

    # Recommendations
    recs = report_data.get("recommendations", [])
    if recs:
        html += '<div class="card"><h2>Recommendations</h2><table><thead><tr><th>Recommendation</th><th>Impact</th><th>Effort</th><th>Category</th></tr></thead><tbody>'
        for rec in recs:
            html += f"<tr><td><strong>{rec['title']}</strong><br><small>{rec['description'][:100]}...</small></td><td>{rec['impact']}</td><td>{rec['effort']}</td><td>{rec['category']}</td></tr>"
        html += '</tbody></table></div>'

    html += f'<div class="footer"><p>Report generated by ML Automation Platform</p><p>{generated_at}</p></div></div></body></html>'
    return html


def generate_excel_report(report_data):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        overview_df = pd.DataFrame([
            {"Metric": "Rows", "Value": report_data.get("rows", 0)},
            {"Metric": "Columns", "Value": report_data.get("columns", 0)},
            {"Metric": "Missing Percentage", "Value": report_data.get("missing_percentage", 0)},
            {"Metric": "Duplicates", "Value": report_data.get("duplicates", 0)},
            {"Metric": "Generated At", "Value": report_data.get("generated_at", "")},
        ])
        overview_df.to_excel(writer, sheet_name="Data Overview", index=False)

        col_profiles = report_data.get("column_profiles", {})
        if col_profiles:
            pd.DataFrame(col_profiles).T.to_excel(writer, sheet_name="Column Statistics")

        model_results = report_data.get("model_results", [])
        if model_results:
            pd.DataFrame([{k: v for k, v in r.items() if k not in ["model", "scaler"]}
                          for r in model_results if r.get("is_trained")]).to_excel(writer, sheet_name="Model Results", index=False)

        issues = report_data.get("issues", [])
        if issues:
            pd.DataFrame(issues).to_excel(writer, sheet_name="Data Quality Issues", index=False)

        insights = report_data.get("insights", [])
        if insights:
            pd.DataFrame(insights).to_excel(writer, sheet_name="Insights", index=False)

        recommendations = report_data.get("recommendations", [])
        if recommendations:
            pd.DataFrame(recommendations).to_excel(writer, sheet_name="Recommendations", index=False)

    output.seek(0)
    return output


def generate_json_report(report_data):
    return json.dumps(report_data, indent=2, default=str)


# ──────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────
def init_session_state():
    defaults = {
        "data": None, "profile": None, "issues": None,
        "target_column": None, "problem_type": None,
        "model_results": None, "cleaned_data": None,
        "engineered_data": None, "explanations": None,
        "bi_results": None, "step": "upload",
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ──────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.title(" ML Automation")
        st.markdown("---")
        page = st.selectbox("Navigation", PAGES)
        st.markdown("---")

        if st.session_state.data is not None:
            st.subheader("Dataset Info")
            st.metric("Rows", f"{len(st.session_state.data):,}")
            st.metric("Columns", st.session_state.data.shape[1])
            mp = st.session_state.profile.get("missing_percentage", 0) if st.session_state.profile else 0
            st.metric("Missing %", f"{mp:.2f}%")
            if st.session_state.target_column:
                st.success(f"Target: **{st.session_state.target_column}**")

        if st.button(" Reset All Data"):
            for key in ["data", "profile", "issues", "target_column", "problem_type",
                         "model_results", "cleaned_data", "engineered_data",
                         "explanations", "bi_results", "step"]:
                st.session_state[key] = None
            st.rerun()

        st.markdown("---")
        st.caption("ML Automation Platform v2.0")

    return page


# ──────────────────────────────────────────
# PAGE: DATA UPLOAD
# ──────────────────────────────────────────
def show_upload_page():
    st.title(" Data Upload")
    st.markdown("""
    ## Getting Started
    1. Upload your data using the sidebar
    2. Select your target variable
    3. Click through the workflow steps
    4. Get insights and predictions!

    **Supported formats:** CSV, Excel (.xlsx, .xls), JSON, Parquet
    """)

    uploaded_file = st.file_uploader("Upload your dataset", type=["csv", "xlsx", "xls", "json", "parquet"],
                                     help="Supported formats: CSV, Excel, JSON, Parquet")

    if uploaded_file is not None:
        with st.spinner("Loading data..."):
            df = load_file(uploaded_file)

        if df is not None and len(df) > 0:
            st.session_state.data = df
            st.session_state.profile = profile_data(df)
            st.session_state.issues = analyze_data_quality(df, st.session_state.profile)
            st.success(f" Loaded {len(df):,} rows with {len(df.columns)} columns")

            st.subheader("Data Preview")
            st.dataframe(df.head(10), use_container_width=True)

            st.subheader("Quick Statistics")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Rows", f"{len(df):,}")
            c2.metric("Total Columns", len(df.columns))
            c3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
            c4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

            with st.expander("View All Columns"):
                col_list = pd.DataFrame([{
                    "Column": col, "Type": str(df[col].dtype),
                    "Non-Null": df[col].notna().sum(), "Unique": df[col].nunique(),
                    "Missing %": f"{df[col].isnull().sum() / len(df) * 100:.2f}%",
                } for col in df.columns])
                st.dataframe(col_list, use_container_width=True)

            st.markdown("---")
            st.info(" Data loaded! Navigate to **Data Quality** to analyze your dataset.")
        else:
            st.error("Could not load data. Please check the file format.")

    st.markdown("---")
    st.subheader(" Try with Example Dataset")
    example_option = st.selectbox("Select an example dataset", EXAMPLE_DATASETS)

    if st.button("Load Example Dataset"):
        df = get_example_dataset(example_option)
        if len(df) > 0:
            st.session_state.data = df
            st.session_state.profile = profile_data(df)
            st.session_state.issues = analyze_data_quality(df, st.session_state.profile)
            st.success(f" Loaded {len(df):,} rows with {len(df.columns)} columns")
            st.dataframe(df.head(10), use_container_width=True)

    # Target selection
    if st.session_state.data is not None:
        st.markdown("---")
        st.subheader(" Select Target Variable")
        df = st.session_state.data
        potential_targets = []
        for col in df.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in TARGET_KEYWORDS):
                potential_targets.append(col)

        if potential_targets:
            st.info(f" Auto-detected potential targets: {', '.join(potential_targets)}")

        target_col = st.selectbox(
            "Target Column", df.columns.tolist(),
            index=df.columns.tolist().index(potential_targets[0]) if potential_targets else 0,
        )

        if st.button(" Set Target & Detect Problem Type"):
            st.session_state.target_column = target_col
            target_series = df[target_col]
            if pd.api.types.is_numeric_dtype(target_series):
                if target_series.nunique() > 20:
                    st.session_state.problem_type = "regression"
                    st.success(" Problem type: **Regression**")
                else:
                    st.session_state.problem_type = "classification"
                    st.success(f" Problem type: **Classification** ({target_series.nunique()} classes)")
            else:
                st.session_state.problem_type = "classification"
                st.success(f" Problem type: **Classification** ({target_series.nunique()} classes)")
            st.rerun()


# ──────────────────────────────────────────
# PAGE: DATA QUALITY
# ──────────────────────────────────────────
def show_quality_page():
    st.title(" Data Quality Analysis")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return

    df = st.session_state.data
    profile = st.session_state.profile
    issues = st.session_state.issues

    st.subheader(" Data Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", f"{profile['rows']:,}")
    c2.metric("Total Columns", profile['columns'])
    c3.metric("Missing Values", f"{profile['missing_percentage']:.2f}%")
    c4.metric("Duplicates", f"{profile['duplicates']:,}")

    st.markdown("---")
    st.subheader(" Column Types")
    type_counts = {
        "Numerical": len(profile["numerical_columns"]),
        "Categorical": len(profile["categorical_columns"]),
        "Datetime": len(profile["datetime_columns"]),
    }
    st.dataframe(pd.DataFrame({"Type": list(type_counts.keys()), "Count": list(type_counts.values())}), use_container_width=True)

    st.markdown("---")
    st.subheader(" Data Quality Issues")
    critical = [i for i in issues if i["severity"] == "critical"]
    warning = [i for i in issues if i["severity"] == "warning"]
    info = [i for i in issues if i["severity"] == "info"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Critical", len(critical))
    c2.metric("Warning", len(warning))
    c3.metric("Info", len(info))

    for severity, items, label in [("critical", critical, "Critical Issues"),
                                     ("warning", warning, "Warning Issues"),
                                     ("info", info, "Informational")]:
        if items:
            st.markdown(f"#### {label}")
            for issue in items[:15]:
                with st.expander(f"{issue['column'] or 'Dataset'} - {issue['description'][:60]}..."):
                    st.error(issue["description"])
                    st.info(f" Recommendation: {issue['recommendation']}")
                    st.caption(f"Action: **{issue['suggested_action']}**")

    st.markdown("---")
    st.subheader(" Column Details")
    col_details = pd.DataFrame([{
        "Column": col, "Type": info["dtype"], "Missing %": f"{info['missing_pct']:.2f}%",
        "Unique": info["unique"], "Unique %": f"{info['unique_pct']:.2f}%",
    } for col, info in profile["column_profiles"].items()])
    st.dataframe(col_details, use_container_width=True)


# ──────────────────────────────────────────
# PAGE: DATA CLEANING
# ──────────────────────────────────────────
def show_cleaning_page():
    st.title(" Data Cleaning")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return

    df = st.session_state.data
    issues = st.session_state.issues

    st.subheader(" Cleaning Recommendations")
    st.info("Apply cleaning operations based on data quality analysis. Use the checkboxes to select which operations to apply.")

    cleaning_options = {}
    for issue in issues:
        if issue["suggested_action"] in ["apply", "exclude"]:
            col = issue.get("column")
            key = f"{issue['category']} - {col or 'Dataset'}"
            cleaning_options[key] = {"issue": issue, "selected": False}

    if not cleaning_options:
        st.success(" No cleaning operations needed!")
        return

    for name, option in cleaning_options.items():
        with st.expander(name):
            st.write(f"**Issue:** {option['issue']['description']}")
            st.write(f"**Recommendation:** {option['issue']['recommendation']}")
            option["selected"] = st.checkbox("Apply this recommendation", key=name)

    st.markdown("---")
    if st.button(" Apply Selected Cleaning Operations", type="primary"):
        cleaned_df = df.copy()
        applied = []
        for name, option in cleaning_options.items():
            if not option["selected"]:
                continue
            issue = option["issue"]
            col = issue.get("column")

            if issue["suggested_action"] == "exclude" and col and col in cleaned_df.columns:
                cleaned_df = cleaned_df.drop(columns=[col])
                applied.append(f"Excluded column: {col}")

            elif issue["suggested_action"] == "apply" and col:
                params = issue.get("action_params", {})

                if issue["category"] == "missing_values":
                    method = params.get("method", "median")
                    cleaned_df = impute_column(cleaned_df, col, method)
                    applied.append(f"Imputed {col} using {method}")

                elif issue["category"] == "duplicates":
                    initial_len = len(cleaned_df)
                    cleaned_df = cleaned_df.drop_duplicates()
                    applied.append(f"Removed {initial_len - len(cleaned_df)} duplicates")

                elif issue["category"] == "impossible_values":
                    fix = params.get("fix")
                    if fix == "replace_negative":
                        cleaned_df.loc[cleaned_df[col] < 0, col] = np.nan
                        cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                        applied.append(f"Replaced negative values in {col}")
                    elif fix == "replace_outliers":
                        cleaned_df.loc[cleaned_df[col] > 120, col] = np.nan
                        cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                        applied.append(f"Replaced outlier values in {col}")

                elif issue["category"] == "skewness" and params.get("transform") == "log":
                    if (cleaned_df[col] > 0).all():
                        cleaned_df[f"{col}_log"] = np.log(cleaned_df[col])
                        applied.append(f"Created log transform for {col}")

        st.session_state.cleaned_data = cleaned_df
        st.success(f" Applied {len(applied)} cleaning operations")
        for action in applied:
            st.markdown(f"- {action}")

        c1, c2 = st.columns(2)
        c1.metric("Before Shape", f"{df.shape[0]} rows, {df.shape[1]} cols")
        c2.metric("After Shape", f"{cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} cols")

        st.markdown("---")
        st.subheader("Cleaned Data Preview")
        st.dataframe(cleaned_df.head(10), use_container_width=True)


# ──────────────────────────────────────────
# PAGE: EDA & VISUALIZATION
# ──────────────────────────────────────────
def show_eda_page():
    st.title(" Exploratory Data Analysis")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return

    df = st.session_state.data
    st.subheader(" Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing %", f"{df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.2f}%")
    c4.metric("Duplicates %", f"{df.duplicated().sum() / len(df) * 100:.2f}%")
    c5.metric("Memory (MB)", f"{df.memory_usage(deep=True).sum() / (1024*1024):.2f}")

    st.markdown("---")
    st.subheader(" Column Types")
    numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime"]).columns.tolist()
    st.dataframe(pd.DataFrame({
        "Type": ["Numerical", "Categorical", "Datetime", "Total"],
        "Count": [len(numerical_cols), len(categorical_cols), len(datetime_cols), len(df.columns)],
    }), use_container_width=True)

    st.markdown("---")
    st.subheader(" Univariate Analysis")
    analysis_type = st.selectbox("Analysis Type", ["Numerical Columns", "Categorical Columns"])

    if analysis_type == "Numerical Columns" and numerical_cols:
        selected_col = st.selectbox("Select Column", numerical_cols)
        if selected_col:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(create_histogram(df, selected_col), use_container_width=True)
            with c2:
                st.plotly_chart(create_boxplot(df, selected_col), use_container_width=True)

            st.subheader("Statistics")
            series = df[selected_col].dropna()
            stats_df = pd.DataFrame({
                "Statistic": ["Count", "Mean", "Std", "Min", "Q25", "Median", "Q75", "Max", "Skewness", "Kurtosis"],
                "Value": [len(series), round(series.mean(), 4), round(series.std(), 4),
                          round(series.min(), 4), round(series.quantile(0.25), 4),
                          round(series.median(), 4), round(series.quantile(0.75), 4),
                          round(series.max(), 4), round(series.skew(), 4), round(series.kurtosis(), 4)],
            })
            st.dataframe(stats_df, use_container_width=True)

    elif analysis_type == "Categorical Columns" and categorical_cols:
        selected_col = st.selectbox("Select Column", categorical_cols)
        if selected_col:
            st.plotly_chart(create_bar_chart(df, selected_col), use_container_width=True)
            counts = df[selected_col].value_counts()
            counts_df = pd.DataFrame({
                "Value": counts.index.astype(str), "Count": counts.values,
                "Percentage": (counts.values / len(df) * 100).round(2),
            })
            st.dataframe(counts_df, use_container_width=True)

    st.markdown("---")
    st.subheader(" Correlation Analysis")
    if len(numerical_cols) > 1:
        fig = create_correlation_heatmap(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Need at least 2 numerical columns for correlation analysis.")

    if st.session_state.target_column:
        st.markdown("---")
        st.subheader(" Target Analysis")
        target_col = st.session_state.target_column
        problem_type = st.session_state.problem_type
        fig1, fig2, is_imbalanced, extra_info = create_target_analysis(df, target_col, problem_type)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            st.plotly_chart(fig2, use_container_width=True)

        if problem_type == "classification":
            st.markdown("**Class Distribution:**")
            st.json(extra_info)
            if is_imbalanced:
                st.warning(" Class Imbalance Detected! Consider using stratified sampling, class weights, or SMOTE.")
        else:
            st.markdown("**Target Statistics:**")
            st.json(extra_info)


# ──────────────────────────────────────────
# PAGE: FEATURE ENGINEERING
# ──────────────────────────────────────────
def show_feature_engineering_page():
    st.title(" Feature Engineering")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    if st.session_state.target_column is None:
        st.warning(" Please select a target column first!")
        return

    df = st.session_state.data
    problem_type = st.session_state.problem_type
    target_col = st.session_state.target_column

    st.subheader(" Configure Feature Engineering")
    c1, c2 = st.columns(2)
    with c1:
        extract_datetime = st.checkbox("Extract datetime features", value=True)
        log_transform = st.checkbox("Log transform skewed columns", value=True)
        create_interactions = st.checkbox("Create interaction features", value=False)
    with c2:
        encode_categorical = st.checkbox("Encode categorical features", value=True)
        create_ratios = st.checkbox("Create ratio features", value=False)
        select_features = st.checkbox("Feature selection", value=True)

    if st.button(" Run Feature Engineering", type="primary"):
        with st.spinner("Engineering features..."):
            result = engineer_features(df, problem_type, target_col)
            st.session_state.engineered_data = result["df"]
            st.success(" Feature engineering complete!")

            st.subheader(" Feature Engineering Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Original Features", result["feature_count_original"])
            c2.metric("Engineered Features", result["feature_count_engineered"])
            c3.metric("Features Added", len(result["features_created"]))

            st.markdown("---")
            if result["features_created"]:
                st.subheader(" Features Created")
                st.dataframe(pd.DataFrame({"Feature": result["features_created"]}), use_container_width=True)
            if result["features_removed"]:
                st.subheader(" Features Removed")
                st.info(", ".join(result["features_removed"]))

            st.markdown("---")
            st.subheader(" Engineered Data Preview")
            st.dataframe(result["df"].head(10), use_container_width=True)

            st.info(" Feature engineering complete! Navigate to **ML Pipeline** to train models.")


# ──────────────────────────────────────────
# PAGE: ML PIPELINE
# ──────────────────────────────────────────
def show_ml_pipeline_page():
    st.title(" ML Pipeline")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    if st.session_state.target_column is None:
        st.warning(" Please select a target column first!")
        return

    st.subheader(" Select Data")
    use_cleaned = st.checkbox("Use cleaned data (if available)", value=False)
    use_engineered = st.checkbox("Use engineered features (if available)", value=True)

    if use_engineered and st.session_state.engineered_data is not None:
        data = st.session_state.engineered_data
        data_source = "Engineered Features"
    elif use_cleaned and st.session_state.cleaned_data is not None:
        data = st.session_state.cleaned_data
        data_source = "Cleaned Data"
    else:
        data = st.session_state.data
        data_source = "Original Data"

    st.info(f"Using: **{data_source}**")

    c1, c2 = st.columns(2)
    with c1:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    with c2:
        cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)

    if st.button(" Train & Compare Models", type="primary"):
        with st.spinner("Training models..."):
            try:
                results = train_models(data, st.session_state.target_column, st.session_state.problem_type, test_size, cv_folds)
                st.session_state.model_results = results
                st.success(" Model training complete!")
            except Exception as e:
                st.error(f"Error training models: {e}")
                st.exception(e)
                return

    if st.session_state.model_results is not None:
        results = st.session_state.model_results
        trained_results = [r for r in results["results"] if r.get("is_trained")]

        if trained_results:
            st.markdown("---")
            st.subheader(" Model Comparison")

            if results["problem_type"] == "regression":
                best = max(trained_results, key=lambda x: x.get("R2", 0))
                metric_name, metric_value = "R2", best.get("R2", 0)
            else:
                best = max(trained_results, key=lambda x: x.get("F1", 0))
                metric_name, metric_value = "F1", best.get("F1", 0)

            st.success(f" Best Model: **{best['name']}** (Metric: {metric_name} = {metric_value:.4f})")

            c1, c2, c3 = st.columns(3)
            if results["problem_type"] == "regression":
                c1.metric("R2", f"{best.get('R2', 0):.4f}")
                c2.metric("MAE", f"{best.get('MAE', 0):.4f}")
                c3.metric("RMSE", f"{best.get('RMSE', 0):.4f}")
            else:
                c1.metric("F1 Score", f"{best.get('F1', 0):.4f}")
                c2.metric("Accuracy", f"{best.get('Accuracy', 0):.4f}")
                c3.metric("ROC-AUC", f"{best.get('ROC_AUC', 0):.4f}" if best.get("ROC_AUC") else "N/A")

            # CV metrics - use correct key names
            cv_mean_key = f"CV_{metric_name}_Mean"
            cv_std_key = f"CV_{metric_name}_Std"
            cv_mean = best.get(cv_mean_key, 0)
            cv_std = best.get(cv_std_key, 0)
            st.caption(f"Training time: {best.get('training_time', 0):.2f}s | CV {metric_name}: {cv_mean:.4f} ± {cv_std:.4f}")

        st.markdown("---")
        st.subheader(" All Models")
        results_df = pd.DataFrame([
            {"Model": r["name"], "Status": " Trained" if r.get("is_trained") else " Failed"}
            | {k: v for k, v in r.items() if k not in ["name", "is_trained", "model", "scaler", "error"]}
            for r in results["results"]
        ])
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader(" Model Details")
        selected_model = st.selectbox("Select Model", [r["name"] for r in results["results"] if r.get("is_trained")])
        selected_result = next((r for r in results["results"] if r["name"] == selected_model), None)

        if selected_result and selected_result.get("is_trained"):
            if results["problem_type"] == "regression":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("MAE", selected_result.get("MAE", 0))
                c2.metric("RMSE", selected_result.get("RMSE", 0))
                c3.metric("R2", selected_result.get("R2", 0))
                c4.metric("CV R2", f"{selected_result.get('CV_R2_Mean', 0):.4f} ± {selected_result.get('CV_R2_Std', 0):.4f}")
            else:
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Accuracy", selected_result.get("Accuracy", 0))
                c2.metric("Precision", selected_result.get("Precision", 0))
                c3.metric("Recall", selected_result.get("Recall", 0))
                c4.metric("F1", selected_result.get("F1", 0))
                if selected_result.get("ROC_AUC"):
                    c5.metric("ROC-AUC", selected_result["ROC_AUC"])

            if results["problem_type"] == "classification" and selected_result.get("confusion_matrix"):
                st.markdown("---")
                st.subheader("Confusion Matrix")
                cm = np.array(selected_result["confusion_matrix"])
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"],
                    colorscale="Blues", text=cm, texttemplate="%{text}", textfont={"size": 16},
                ))
                fig_cm.update_layout(height=400, title="Confusion Matrix")
                st.plotly_chart(fig_cm, use_container_width=True)


# ──────────────────────────────────────────
# PAGE: HYPERPARAMETER TUNING
# ──────────────────────────────────────────
def show_tuning_page():
    st.title(" Hyperparameter Tuning")
    if st.session_state.model_results is None:
        st.warning(" Please train models first!")
        return

    st.info("Hyperparameter tuning optimizes model performance by searching over parameter grids.")
    st.warning("Full hyperparameter tuning integration requires additional model-specific parameter grids. This is a placeholder for the full implementation.")

    st.markdown("""
    **Currently Supported Methods:**
    - GridSearchCV - Exhaustive search over parameter grid
    - RandomizedSearchCV - Random sampling of parameter space
    - Optuna - Bayesian optimization with pruning
    """)

    if st.button(" Show Implementation Guide"):
        st.code("""
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10],
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_:.4f}")
        """, language="python")


# ──────────────────────────────────────────
# PAGE: EXPLAINABILITY
# ──────────────────────────────────────────
def show_explainability_page():
    st.title(" Model Explainability")
    if st.session_state.model_results is None:
        st.warning(" Please train models first!")
        return

    trained_results = [r for r in st.session_state.model_results["results"] if r.get("is_trained")]
    if not trained_results:
        st.warning("No trained models available.")
        return

    selected_model_name = st.selectbox("Select Model for Explainability", [r["name"] for r in trained_results])

    if st.button(" Generate Explanations", type="primary"):
        with st.spinner("Computing explanations..."):
            try:
                model_index = next(
                    i for i, r in enumerate(st.session_state.model_results["results"])
                    if r["name"] == selected_model_name
                )
                explanations = generate_explanations(st.session_state.model_results, model_index)
                st.session_state.explanations = explanations
                st.success(" Explanations generated!")
            except Exception as e:
                st.error(f"Error generating explanations: {e}")
                st.exception(e)

    if st.session_state.explanations:
        explanations = st.session_state.explanations

        if "feature_importance" in explanations and explanations["feature_importance"] is not None:
            st.subheader(" Feature Importance")
            fi_df = explanations["feature_importance"]
            fig_fi = go.Figure(data=go.Bar(x=fi_df["importance"], y=fi_df["feature"], orientation="h", marker_color="steelblue"))
            fig_fi.update_layout(title="Feature Importance", height=400 + len(fi_df) * 20, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_fi, use_container_width=True)
            st.dataframe(fi_df, use_container_width=True)

        if "shap_ranking" in explanations and explanations["shap_ranking"]:
            st.subheader(" SHAP Feature Importance")
            shap_df = pd.DataFrame(explanations["shap_ranking"])
            fig_shap = go.Figure(data=go.Bar(x=shap_df["shap_importance"], y=shap_df["feature"], orientation="h", marker_color="coral"))
            fig_shap.update_layout(title="SHAP Importance", height=400 + len(shap_df) * 20, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_shap, use_container_width=True)

        if "permutation_importance" in explanations and explanations["permutation_importance"]:
            st.subheader(" Permutation Importance")
            perm_df = pd.DataFrame(explanations["permutation_importance"])
            fig_perm = go.Figure(data=go.Bar(x=perm_df["importance_mean"], y=perm_df["feature"], orientation="h", marker_color="seagreen"))
            fig_perm.update_layout(title="Permutation Importance", height=400 + len(perm_df) * 20, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_perm, use_container_width=True)

        if "top_features" in explanations and explanations["top_features"]:
            st.subheader(" Top 10 Most Important Features")
            st.dataframe(pd.DataFrame(explanations["top_features"]), use_container_width=True)


# ──────────────────────────────────────────
# PAGE: PREDICTIONS
# ──────────────────────────────────────────
def show_predictions_page():
    st.title(" Predictions")
    if st.session_state.model_results is None:
        st.warning(" Please train models first!")
        return

    trained_results = [r for r in st.session_state.model_results["results"] if r.get("is_trained")]
    if not trained_results:
        st.warning("No trained models available.")
        return

    best_model = get_best_model(st.session_state.model_results)
    if best_model is None:
        st.warning("No trained model available for predictions.")
        return

    st.success(f"Using model: **{best_model['name']}**")

    st.subheader(" Single Prediction")
    feature_names = st.session_state.model_results["feature_columns"]
    input_data = {}
    cols = st.columns(3)
    data = st.session_state.data if st.session_state.data is not None else pd.DataFrame()

    for i, col in enumerate(feature_names[:18]):
        with cols[i % 3]:
            if col in data.columns:
                sample_val = data[col].dropna().sample(1).iloc[0] if len(data[col].dropna()) > 0 else 0
                if pd.api.types.is_numeric_dtype(data[col]):
                    input_data[col] = st.number_input(col, value=float(sample_val) if pd.notna(sample_val) else 0.0)
                else:
                    input_data[col] = st.text_input(col, value=str(sample_val))
            else:
                input_data[col] = st.text_input(col, value="")

    if st.button(" Make Prediction", type="primary", use_container_width=True):
        try:
            result = predict_single(st.session_state.model_results, input_data)
            st.markdown("---")
            st.subheader("Prediction Result")

            if st.session_state.problem_type == "regression":
                st.metric("Predicted Value", f"{result['prediction']:,.2f}")
            else:
                st.metric("Prediction", result["prediction"])
                if "probability" in result:
                    st.metric("Probability", f"{result['probability']:.2%}")
                if "risk_category" in result:
                    st.markdown(f"**Risk Level:** {result['risk_category']}")
                    risk_map = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
                    st.progress(risk_map.get(result["risk_category"], 0.5))

            if "class_probabilities" in result:
                st.markdown("---")
                st.subheader("Class Probabilities")
                prob_df = pd.DataFrame([
                    {"Class": "Class 0", "Probability": result["class_probabilities"]["class_0"]},
                    {"Class": "Class 1", "Probability": result["class_probabilities"]["class_1"]},
                ])
                st.dataframe(prob_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")

    st.markdown("---")
    st.subheader(" Batch Prediction")
    st.markdown("Upload a CSV file with new data to make batch predictions.")

    batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"])
    if batch_file is not None:
        batch_df = load_file(batch_file)
        if batch_df is not None:
            st.info(f"Uploaded **{len(batch_df)}** records for prediction")
            if st.button(" Run Batch Prediction", type="primary"):
                try:
                    result_df = predict_batch(st.session_state.model_results, batch_df)
                    st.success(f" Batch prediction complete! {len(result_df)} predictions made")
                    st.dataframe(result_df.head(10), use_container_width=True)
                    csv = result_df.to_csv(index=False)
                    st.download_button(" Download Predictions CSV", csv, "predictions.csv", "text/csv")
                except Exception as e:
                    st.error(f"Batch prediction error: {e}")


# ──────────────────────────────────────────
# PAGE: BUSINESS INTELLIGENCE
# ──────────────────────────────────────────
def show_business_intelligence_page():
    st.title(" Business Intelligence")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return
    if st.session_state.target_column is None:
        st.warning(" Please select a target column first!")
        return

    if st.button(" Generate Business Insights", type="primary"):
        with st.spinner("Analyzing data for business insights..."):
            try:
                df = (st.session_state.engineered_data or st.session_state.cleaned_data or st.session_state.data)
                bi_results = generate_business_insights(
                    df, st.session_state.target_column, st.session_state.problem_type,
                    st.session_state.model_results["results"] if st.session_state.model_results else [],
                )
                st.session_state.bi_results = bi_results
                st.success(" Insights generated!")
            except Exception as e:
                st.error(f"Error generating insights: {e}")
                st.exception(e)

    if st.session_state.bi_results:
        bi = st.session_state.bi_results

        st.subheader(" Key Insights")
        for i, insight in enumerate(bi["insights"], 1):
            with st.expander(f"Insight {i}: {insight['title']}"):
                st.markdown(f"**{insight['description']}**")
                if insight.get("evidence"):
                    st.markdown("**Evidence:**")
                    for ev in insight["evidence"]:
                        st.markdown(f"- {ev}")
                st.caption(f"Priority: **{insight.get('priority', 'medium')}** | Category: {insight.get('category', 'N/A')}")

        st.markdown("---")
        st.subheader(" Recommendations")
        for i, rec in enumerate(bi["recommendations"], 1):
            st.markdown(f"### {rec['title']}\n{rec['description']}\n**Impact:** {rec['impact']} | **Effort:** {rec['effort']} | **Category:** {rec['category']}")
            if rec.get("evidence"):
                st.markdown("*Evidence:*")
                for ev in rec["evidence"]:
                    st.markdown(f"- {ev}")
            st.markdown("---")

        st.markdown("---")
        st.subheader(" Questions Worth Investigating")
        for i, question in enumerate(bi.get("questions", []), 1):
            st.markdown(f"{i}. {question}")

        st.markdown("---")
        st.subheader(" Export Insights")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button(" Export as JSON"):
                st.download_button("Download JSON", json.dumps(bi, indent=2, default=str), "insights.json", "application/json")
        with c2:
            if st.button(" Export as HTML"):
                html = generate_html_report({
                    "title": "Business Insights Report", "insights": bi["insights"],
                    "recommendations": bi["recommendations"],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": "Analysis", "rows": len(st.session_state.data),
                    "columns": len(st.session_state.data.columns),
                })
                st.download_button("Download HTML", html, "insights.html", "text/html")
        with c3:
            if st.button(" Export as Excel"):
                excel_buf = generate_excel_report({
                    "title": "Business Insights", "insights": bi["insights"],
                    "recommendations": bi["recommendations"],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                st.download_button("Download Excel", excel_buf.getvalue(), "insights.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ──────────────────────────────────────────
# PAGE: REPORTS
# ──────────────────────────────────────────
def show_reports_page():
    st.title(" Generate Reports")
    if st.session_state.data is None:
        st.warning(" Please upload data first!")
        return

    st.subheader(" Select Report Contents")
    c1, c2 = st.columns(2)
    with c1:
        include_insights = st.checkbox("Business Insights", value=True)
        include_recommendations = st.checkbox("Recommendations", value=True)
        include_model_results = st.checkbox("Model Performance", value=st.session_state.model_results is not None)
        include_feature_importance = st.checkbox("Feature Importance", value=False)
    with c2:
        include_data_quality = st.checkbox("Data Quality Report", value=True)
        include_column_stats = st.checkbox("Column Statistics", value=True)
        include_kpis = st.checkbox("KPIs", value=False)

    report_title = st.text_input("Report Title", value="ML Analysis Report")

    if st.button(" Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            try:
                report_data = {
                    "title": report_title,
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": "ML Analysis",
                    "rows": len(st.session_state.data),
                    "columns": len(st.session_state.data.columns),
                    "missing_percentage": st.session_state.profile.get("missing_percentage", 0) if st.session_state.profile else 0,
                    "duplicates": st.session_state.profile.get("duplicates", 0) if st.session_state.profile else 0,
                    "column_profiles": st.session_state.profile.get("column_profiles", {}) if st.session_state.profile else {},
                }

                if include_data_quality and st.session_state.issues:
                    report_data["issues"] = st.session_state.issues
                if include_column_stats and st.session_state.profile:
                    report_data["column_profiles"] = st.session_state.profile.get("column_profiles", {})
                if include_model_results and st.session_state.model_results:
                    report_data["model_results"] = [
                        {k: v for k, v in r.items() if k not in ["model", "scaler"]}
                        for r in st.session_state.model_results["results"]
                    ]
                    report_data["problem_type"] = st.session_state.problem_type
                if include_insights and st.session_state.bi_results:
                    report_data["insights"] = st.session_state.bi_results["insights"]
                if include_recommendations and st.session_state.bi_results:
                    report_data["recommendations"] = st.session_state.bi_results["recommendations"]

                report_format = st.selectbox("Report Format", ["HTML", "Excel", "JSON", "PDF (via HTML)"])
                st.markdown("---")

                if report_format == "HTML":
                    html_report = generate_html_report(report_data)
                    st.download_button(" Download HTML Report", html_report, f"{report_title.replace(' ', '_')}.html", "text/html", type="primary")
                    st.markdown("---")
                    st.subheader(" Report Preview")
                    st.html(html_report[:5000], height=600)

                elif report_format == "Excel":
                    excel_buf = generate_excel_report(report_data)
                    st.download_button(" Download Excel Report", excel_buf.getvalue(), f"{report_title.replace(' ', '_')}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")

                elif report_format == "JSON":
                    json_str = generate_json_report(report_data)
                    st.download_button(" Download JSON Report", json_str, f"{report_title.replace(' ', '_')}.json", "application/json", type="primary")
                    st.markdown("---")
                    st.subheader(" JSON Preview")
                    st.code(json_str[:2000], language="json")

                elif report_format == "PDF (via HTML)":
                    html_report = generate_html_report(report_data)
                    st.info(" Download the HTML file and open it in a browser. Then use Ctrl+P (or Cmd+P) to save as PDF.")
                    st.download_button(" Download HTML (convert to PDF)", html_report, f"{report_title.replace(' ', '_')}.html", "text/html", type="primary")

                st.success(" Report generated!")

            except Exception as e:
                st.error(f"Error generating report: {e}")
                st.exception(e)


# ──────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────
def main():
    init_session_state()
    page = render_sidebar()

    page_map = {
        "Data Upload": show_upload_page,
        "Data Quality": show_quality_page,
        "Data Cleaning": show_cleaning_page,
        "EDA & Visualization": show_eda_page,
        "Feature Engineering": show_feature_engineering_page,
        "ML Pipeline": show_ml_pipeline_page,
        "Hyperparameter Tuning": show_tuning_page,
        "Explainability": show_explainability_page,
        "Predictions": show_predictions_page,
        "Business Intelligence": show_business_intelligence_page,
        "Reports": show_reports_page,
    }

    render_fn = page_map.get(page)
    if render_fn:
        render_fn()


if __name__ == "__main__":
    main()