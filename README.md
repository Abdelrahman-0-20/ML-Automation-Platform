# ML Automation Platform

A modular, Streamlit-based ML pipeline platform that automates the entire data science workflow.

## Features

- **Data Upload** - CSV, Excel, JSON, Parquet support
- **Data Profiling** - Automatic schema detection and quality analysis
- **Data Cleaning** - Intelligent handling of missing values, outliers, duplicates
- **EDA & Visualization** - Comprehensive exploratory data analysis with Plotly
- **Feature Engineering** - Automatic feature creation and selection
- **ML Pipeline** - Train and compare multiple algorithms (Regression & Classification)
- **Model Explainability** - SHAP values, feature importance, permutation importance
- **Predictions** - Single and batch prediction interface
- **Business Intelligence** - AI-powered insights and recommendations
- **Reports** - Generate HTML, Excel, JSON reports

## Project Structure

```
pipline editing/
├── run.py                  # Entry point
├── requirements.txt        # Dependencies
├── README.md              # This file
├── app/
│   ├── __init__.py
│   ├── main.py            # Streamlit app & page renderers
│   └── config.py          # Constants & configuration
├── pipeline/
│   ├── __init__.py
│   ├── data_loader.py     # Data ingestion
│   ├── profiler.py        # Data profiling
│   ├── quality.py         # Data quality analysis
│   ├── cleaning.py        # Data cleaning
│   ├── eda.py             # EDA & visualization
│   ├── features.py        # Feature engineering
│   ├── modeling.py        # ML model training
│   ├── explainability.py  # SHAP & feature importance
│   ├── predictions.py     # Single & batch predictions
│   ├── business_intel.py  # Business insights
│   └── reports.py         # Report generation
├── utils/
│   ├── __init__.py
│   └── helpers.py         # Utility helpers
└── reports/
    └── __init__.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run run.py
```

## Key Improvements Over Original

- **Modular architecture** - Separated into logical pipeline modules
- **Bug fixes** - Fixed import order, missing keys, wrong dict keys, st.progress misuse
- **Efficiency** - Proper caching, lazy imports, reduced redundancy
- **Type safety** - Added type hints throughout
- **Error handling** - Proper try/except with meaningful messages
- **Session state management** - Centralized initialization and reset
- **Best model selection** - Predictions use the best trained model, not the first one
