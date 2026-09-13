"""Configuration constants and text strings for the ML Automation Platform."""

from typing import Dict

# Page configuration
PAGE_CONFIG: Dict[str, str] = {
    "page_title": "ML Automation Platform",
    "page_icon": "",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# Navigation pages
PAGES = [
    "Data Upload",
    "Data Quality",
    "Data Cleaning",
    "EDA & Visualization",
    "Feature Engineering",
    "ML Pipeline",
    "Hyperparameter Tuning",
    "Explainability",
    "Predictions",
    "Business Intelligence",
    "Reports",
]

# Example datasets
EXAMPLE_DATASETS = [
    "Customer Churn Prediction",
    "Iris Classification",
    "Breast Cancer",
    "Housing Prices",
    "Wine Quality",
]

# Target column auto-detection keywords
TARGET_KEYWORDS = [
    "target", "target_variable", "label", "y", "output",
    "class", "churn", "purchase", "sales", "revenue", "price",
]

# ID column detection keywords
ID_KEYWORDS = ["id", "identifier", "uuid", "guid", "key"]

# Age-like column keywords
AGE_KEYWORDS = ["age", "years", "old"]

# Text column skip keywords
TEXT_SKIP_KEYWORDS = ["id", "identifier", "uuid", "guid", "key", "code"]

# Quality thresholds
MISSING_HIGH_THRESHOLD = 10  # percent overall
MISSING_CRITICAL_THRESHOLD = 50  # percent per column
MISSING_WARNING_THRESHOLD = 20  # percent per column
MISSING_INFO_THRESHOLD = 5  # percent per column
NEAR_CONSTANT_MODE_THRESHOLD = 95  # percent
HIGH_CARDINALITY_THRESHOLD = 50  # unique values
IMBALANCE_RATIO_THRESHOLD = 3  # for classification
SKEWNESS_THRESHOLD = 3  # for info-level skewness
SKEWNESS_LOG_THRESHOLD = 2  # for log transform suggestion
AGE_MAX_REASONABLE = 120

# Model defaults
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 5
DEFAULT_N_ESTIMATORS = 100
DEFAULT_MAX_DEPTH = 10
DEFAULT_RANDOM_STATE = 42

# Prediction thresholds
RISK_HIGH_THRESHOLD = 0.7
RISK_MEDIUM_THRESHOLD = 0.4

# Batch prediction limit
MAX_BATCH_PREVIEW_ROWS = 100

# SHAP sample limit
SHAP_MAX_SAMPLES = 100

# Correlation heatmap column limit
CORR_HEATMAP_MAX_COLS = 20

# Feature selection top-k
FEATURE_SELECTION_TOP_K = 20

# Report section keys
REPORT_SECTIONS = [
    "data_overview",
    "data_quality_issues",
    "column_statistics",
    "model_performance",
    "business_insights",
    "recommendations",
]
