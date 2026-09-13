"""Business intelligence and insights generation for the ML Automation Platform."""

from typing import Any, Dict, List

import pandas as pd


def generate_business_insights(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    model_results: List[Dict],
) -> Dict[str, Any]:
    """Generate business intelligence insights, recommendations, and questions."""
    insights: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []

    # 1. Target distribution insights
    _add_target_insights(df, target_column, problem_type, insights, recommendations)

    # 2. Feature importance insights (if model trained)
    _add_model_insights(model_results, problem_type, insights, recommendations)

    # 3. Data quality insights
    _add_data_quality_insights(df, insights)

    # 4. General recommendations
    recommendations.append({
        "title": "Validate with Domain Experts",
        "description": "Review the findings with domain experts to ensure the insights align with business knowledge and constraints.",
        "evidence": [],
        "impact": "high",
        "effort": "low",
        "category": "validation",
    })

    return {
        "insights": insights,
        "recommendations": recommendations,
        "kpis": [],
        "questions": [
            "What factors most influence the target variable?",
            "Are there segments of the data with different patterns?",
            "How does the target variable change over time?",
            "What interventions might improve the target outcome?",
            "Are there any data quality issues affecting the analysis?",
        ],
    }


def _add_target_insights(df, target_column, problem_type, insights, recommendations) -> None:
    """Add insights about the target variable distribution."""
    target = df[target_column]

    if problem_type == "classification":
        value_counts = target.value_counts()
        total = len(target)

        for cls, count in value_counts.items():
            pct = (count / total) * 100
            insights.append({
                "title": f"Class '{cls}' Distribution",
                "description": f"Class '{cls}' represents {pct:.1f}% of the data ({count} samples)",
                "evidence": [f"Count: {count}", f"Percentage: {pct:.1f}%"],
                "priority": "high" if pct < 10 else "medium",
                "category": "distribution",
            })

        # Class imbalance insight
        if len(value_counts) > 1:
            imbalance_ratio = value_counts.max() / value_counts.min()
            if imbalance_ratio > 3:
                recommendations.append({
                    "title": "Address Class Imbalance",
                    "description": f"Significant class imbalance detected (ratio: {imbalance_ratio:.1f}:1). Consider SMOTE, class weights, or stratified sampling.",
                    "evidence": [
                        f"Majority class: {value_counts.index[0]} ({value_counts.iloc[0]})",
                        f"Minority class: {value_counts.index[-1]} ({value_counts.iloc[-1]})",
                        f"Ratio: {imbalance_ratio:.1f}:1",
                    ],
                    "impact": "high",
                    "effort": "medium",
                    "category": "data_quality",
                })
    else:
        stats = {
            "mean": float(target.mean()),
            "median": float(target.median()),
            "std": float(target.std()),
            "min": float(target.min()),
            "max": float(target.max()),
        }

        insights.append({
            "title": "Target Variable Statistics",
            "description": f"Target variable statistics: Mean={stats['mean']:.2f}, Median={stats['median']:.2f}, Std={stats['std']:.2f}",
            "evidence": [
                f"Mean: {stats['mean']:.2f}",
                f"Median: {stats['median']:.2f}",
                f"Std Dev: {stats['std']:.2f}",
                f"Range: {stats['min']:.2f} - {stats['max']:.2f}",
            ],
            "priority": "medium",
            "category": "statistics",
        })

        if abs(target.skew()) > 2:
            insights.append({
                "title": "Target Variable Skewness",
                "description": f"Target variable is highly skewed ({target.skew():.2f}). Consider log transformation for better model performance.",
                "evidence": [f"Skewness: {target.skew():.2f}"],
                "priority": "medium",
                "category": "distribution",
            })


def _add_model_insights(model_results, problem_type, insights, recommendations) -> None:
    """Add insights about model performance."""
    if not model_results or not model_results[0].get("is_trained"):
        return

    best_model = max(model_results, key=lambda x: x.get("R2", x.get("F1", 0)))

    if problem_type == "regression":
        insights.append({
            "title": f"Best Model Performance: {best_model['name']}",
            "description": f"The best performing model is {best_model['name']} with R²={best_model['R2']:.4f}",
            "evidence": [
                f"R²: {best_model['R2']:.4f}",
                f"MAE: {best_model['MAE']:.4f}",
                f"RMSE: {best_model['RMSE']:.4f}",
            ],
            "priority": "high",
            "category": "performance",
        })

        if best_model["R2"] < 0.5:
            recommendations.append({
                "title": "Improve Model Performance",
                "description": f"Current best R² is {best_model['R2']:.4f}, explaining only {best_model['R2']*100:.1f}% of variance. Consider feature engineering, more data, or different algorithms.",
                "evidence": [f"Best R²: {best_model['R2']:.4f}"],
                "impact": "high",
                "effort": "high",
                "category": "modeling",
            })
    else:
        insights.append({
            "title": f"Best Model Performance: {best_model['name']}",
            "description": f"The best performing model is {best_model['name']} with F1={best_model['F1']:.4f}",
            "evidence": [
                f"F1 Score: {best_model['F1']:.4f}",
                f"Accuracy: {best_model['Accuracy']:.4f}",
                f"ROC-AUC: {best_model.get('ROC_AUC', 'N/A')}",
            ],
            "priority": "high",
            "category": "performance",
        })


def _add_data_quality_insights(df, insights) -> None:
    """Add insights about data quality."""
    missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    if missing_pct > 5:
        insights.append({
            "title": "Data Quality Concern",
            "description": f"Dataset has {missing_pct:.1f}% missing values overall.",
            "evidence": [
                f"Total missing cells: {df.isnull().sum().sum()}",
                f"Missing percentage: {missing_pct:.1f}%",
            ],
            "priority": "medium",
            "category": "data_quality",
        })

    duplicates = df.duplicated().sum()
    if duplicates > 0:
        insights.append({
            "title": "Duplicate Records",
            "description": f"Found {duplicates} duplicate rows ({(duplicates/len(df))*100:.2f}% of data).",
            "evidence": [
                f"Duplicate count: {duplicates}",
                f"Percentage: {(duplicates/len(df))*100:.2f}%",
            ],
            "priority": "medium",
            "category": "data_quality",
        })
