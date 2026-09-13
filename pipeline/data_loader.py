"""Data ingestion functions for the ML Automation Platform."""

import io
import json
from typing import Optional

import pandas as pd
import streamlit as st


def load_csv(uploaded_file) -> Optional[pd.DataFrame]:
    """Load CSV file from streamlit file uploader."""
    try:
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None


def load_excel(uploaded_file) -> Optional[pd.DataFrame]:
    """Load Excel file from streamlit file uploader."""
    try:
        return pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error loading Excel: {e}")
        return None


def load_json(uploaded_file) -> Optional[pd.DataFrame]:
    """Load JSON file from streamlit file uploader."""
    try:
        content = uploaded_file.read()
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


def load_parquet(uploaded_file) -> Optional[pd.DataFrame]:
    """Load Parquet file from streamlit file uploader."""
    try:
        return pd.read_parquet(uploaded_file)
    except Exception as e:
        st.error(f"Error loading Parquet: {e}")
        return None


def load_file(uploaded_file) -> Optional[pd.DataFrame]:
    """Dispatch to the correct loader based on file extension."""
    ext = uploaded_file.name.split(".")[-1].lower()
    loaders = {
        "csv": load_csv,
        "xlsx": load_excel,
        "xls": load_excel,
        "json": load_json,
        "parquet": load_parquet,
    }
    loader = loaders.get(ext)
    if loader is None:
        st.error(f"Unsupported file type: {ext}")
        return None
    return loader(uploaded_file)


def get_example_dataset(name: str):
    """Load a built-in example dataset by name."""
    from sklearn.datasets import load_breast_cancer, load_iris, fetch_openml

    if name == "Customer Churn Prediction":
        return _load_customer_churn()
    if name == "Iris Classification":
        return _load_iris()
    if name == "Breast Cancer":
        return _load_breast_cancer()
    if name == "Housing Prices":
        return _load_housing()
    if name == "Wine Quality":
        return _load_wine()

    st.error(f"Unknown dataset: {name}")
    return pd.DataFrame()


def _load_customer_churn() -> pd.DataFrame:
    """Generate synthetic customer churn dataset."""
    import numpy as np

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
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
        ),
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
        0.1
        + 0.2 * (df["contract_type"] == "Month-to-month").astype(float)
        + 0.15 * (df["num_support_tickets"] > 3).astype(float)
        + 0.1 * (df["age"] < 25).astype(float)
        - 0.15 * (df["tenure_months"] > 24).astype(float)
        + 0.1 * (df["monthly_charges"] > 80).astype(float)
    )
    df["churn"] = (np.random.random(n) < churn_prob).astype(int)
    return df


def _load_iris() -> pd.DataFrame:
    """Load the Iris dataset."""
    from sklearn.datasets import load_iris

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df["species"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df


def _load_breast_cancer() -> pd.DataFrame:
    """Load the Breast Cancer dataset."""
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    return df


def _load_housing() -> pd.DataFrame:
    """Load the Housing Prices dataset with a synthetic fallback."""
    import numpy as np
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
    """Generate synthetic housing dataset as fallback."""
    import numpy as np

    np.random.seed(42)
    n = 1000
    return pd.DataFrame({
        "CRIM": np.random.exponential(1, n),
        "ZN": np.random.uniform(0, 100, n),
        "INDUS": np.random.uniform(0, 20, n),
        "CHAS": np.random.choice([0, 1], n),
        "NOX": np.random.uniform(0.3, 0.8, n),
        "RM": np.random.normal(6, 1, n),
        "AGE": np.random.uniform(0, 100, n),
        "DIS": np.random.uniform(1, 10, n),
        "RAD": np.random.randint(1, 25, n),
        "TAX": np.random.uniform(100, 800, n),
        "PTRATIO": np.random.uniform(10, 22, n),
        "B": np.random.uniform(-100, 400, n),
        "LSTAT": np.random.uniform(1, 30, n),
        "MEDV": np.random.normal(25, 8, n),
    })


def _load_wine() -> pd.DataFrame:
    """Load the Wine Quality dataset with a synthetic fallback."""
    import numpy as np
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
    """Generate synthetic wine dataset as fallback."""
    import numpy as np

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
