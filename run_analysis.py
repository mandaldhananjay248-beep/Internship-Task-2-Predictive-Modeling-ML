"""Reproducible Breast Cancer Wisconsin classification project.

Run from the project root with: python run_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Use a non-interactive backend so the script also works in headless environments.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
MODEL_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

# In scikit-learn's Breast Cancer Wisconsin dataset, 0 is malignant and 1 is benign.
# Treat malignant as the positive class so recall reflects malignant cases detected.
MALIGNANT_LABEL = 0
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["Malignant", "Benign"]


def create_output_directories() -> None:
    """Create the folders used for exported data, figures, results, and models."""
    for directory in (DATA_DIR, FIGURES_DIR, RESULTS_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_and_export_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load the built-in dataset and export an easy-to-read CSV copy."""
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data.copy()
    target = dataset.target.copy()
    target_names = np.asarray(dataset.target_names)

    exported_data = features.copy()
    exported_data["diagnosis"] = target.map(
        {index: name.title() for index, name in enumerate(target_names)}
    )
    exported_data.to_csv(DATA_DIR / "breast_cancer_wisconsin.csv", index=False)
    return features, target


def perform_eda(features: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
    """Check data quality, summarize classes, and save introductory visualizations."""
    full_data = features.copy()
    full_data["diagnosis"] = target

    missing_by_column = full_data.isna().sum()
    duplicate_feature_rows = int(features.duplicated().sum())
    duplicate_full_rows = int(full_data.duplicated().sum())
    class_counts = target.map({0: "Malignant", 1: "Benign"}).value_counts()
    class_counts = class_counts.reindex(CLASS_NAMES, fill_value=0)

    quality_summary = pd.DataFrame(
        [
            {
                "rows": len(features),
                "feature_count": features.shape[1],
                "missing_cells": int(missing_by_column.sum()),
                "duplicate_feature_rows": duplicate_feature_rows,
                "duplicate_full_rows": duplicate_full_rows,
            }
        ]
    )
    quality_summary.to_csv(RESULTS_DIR / "data_quality_summary.csv", index=False)
    missing_by_column.rename("missing_values").to_csv(
        RESULTS_DIR / "missing_values_by_column.csv", header=True
    )
    class_counts.rename_axis("diagnosis").rename("count").to_csv(
        RESULTS_DIR / "class_distribution.csv", header=True
    )

    sns.set_theme(style="whitegrid", context="talk")

    # Plot class counts to make the dataset's label balance visible.
    fig, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(class_counts.index, class_counts.values, color=["#b23a48", "#3973ac"])
    axis.set(title="Breast Cancer Diagnosis Class Distribution", xlabel="Diagnosis", ylabel="Samples")
    axis.bar_label(bars, padding=4, fmt="%d")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # The full dataset has 30 numeric measurements; annotate a compact heatmap.
    fig, axis = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        features.corr(),
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.15,
        cbar_kws={"shrink": 0.75, "label": "Pearson correlation"},
        ax=axis,
    )
    axis.set_title("Feature Correlation Heatmap", pad=18)
    axis.tick_params(axis="x", labelrotation=90, labelsize=7)
    axis.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "row_count": len(features),
        "feature_count": features.shape[1],
        "missing_cells": int(missing_by_column.sum()),
        "missing_columns": missing_by_column[missing_by_column > 0].to_dict(),
        "duplicate_feature_rows": duplicate_feature_rows,
        "duplicate_full_rows": duplicate_full_rows,
        "class_counts": {name: int(count) for name, count in class_counts.items()},
    }


def build_models() -> dict[str, Any]:
    """Return the requested classifiers; scaling is fitted only within the LR pipeline."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def malignant_probabilities(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Return predicted probabilities for malignant cases, regardless of class order."""
    malignant_column = int(np.flatnonzero(model.classes_ == MALIGNANT_LABEL)[0])
    return model.predict_proba(features)[:, malignant_column]


def evaluate_models(
    models: dict[str, Any],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Fit each model on training data and calculate test-set metrics and reports."""
    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, dict[str, Any]] = {}
    report_sections: list[str] = []

    for model_name, model in models.items():
        # Split before fitting; any learned preprocessing (including scaling) sees x_train only.
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = malignant_probabilities(model, x_test)
        malignant_truth = (y_test.to_numpy() == MALIGNANT_LABEL).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, pos_label=MALIGNANT_LABEL, zero_division=0
            ),
            "recall": recall_score(y_test, predictions, pos_label=MALIGNANT_LABEL, zero_division=0),
            "f1_score": f1_score(
                y_test, predictions, pos_label=MALIGNANT_LABEL, zero_division=0
            ),
            "roc_auc": roc_auc_score(malignant_truth, probabilities),
        }
        rows.append({"model": model_name, **metrics})
        fitted_models[model_name] = {
            "estimator": model,
            "predictions": predictions,
            "malignant_probabilities": probabilities,
            "metrics": metrics,
        }
        report = classification_report(
            y_test,
            predictions,
            labels=CLASS_LABELS,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
        report_sections.append(
            f"{model_name}\n{'-' * len(model_name)}\n{report}"
        )

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    (RESULTS_DIR / "classification_reports.txt").write_text(
        "\n\n".join(report_sections), encoding="utf-8"
    )
    return results, fitted_models


def plot_model_comparison(results: pd.DataFrame) -> None:
    """Save a side-by-side comparison of all required classification metrics."""
    plot_data = results.melt(
        id_vars="model", var_name="metric", value_name="score"
    )
    fig, axis = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=plot_data,
        x="metric",
        y="score",
        hue="model",
        hue_order=results["model"].tolist(),
        ax=axis,
        palette="colorblind",
    )
    axis.set(title="Test-Set Model Performance", xlabel="Metric", ylabel="Score")
    axis.set_ylim(0, 1.05)
    axis.legend(title="Model", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(fitted_models: dict[str, dict[str, Any]], y_test: pd.Series) -> None:
    """Save confusion matrices with malignant first in both axes."""
    model_names = list(fitted_models)
    fig, axes = plt.subplots(1, len(model_names), figsize=(18, 5.5))
    for axis, model_name in zip(axes, model_names):
        matrix = confusion_matrix(
            y_test, fitted_models[model_name]["predictions"], labels=CLASS_LABELS
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=axis,
        )
        axis.set(title=model_name, xlabel="Predicted diagnosis", ylabel="Actual diagnosis")
    fig.suptitle("Confusion Matrices (Malignant First)", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    fitted_models: dict[str, dict[str, Any]], y_test: pd.Series
) -> None:
    """Save ROC curves with malignant cases treated as the positive class."""
    malignant_truth = (y_test.to_numpy() == MALIGNANT_LABEL).astype(int)
    fig, axis = plt.subplots(figsize=(8, 7))
    for model_name, result in fitted_models.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            malignant_truth, result["malignant_probabilities"]
        )
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=2,
            label=f"{model_name} (AUC = {result['metrics']['roc_auc']:.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        title="Receiver Operating Characteristic Curves",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate (Malignant Recall)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def model_feature_importance(model: Any) -> tuple[np.ndarray, str]:
    """Extract native tree importance or absolute standardized LR coefficients."""
    classifier = model.named_steps["classifier"] if isinstance(model, Pipeline) else model
    if isinstance(classifier, LogisticRegression):
        return np.abs(classifier.coef_[0]), "Absolute standardized coefficient"
    return classifier.feature_importances_, "Feature importance"


def plot_feature_importance(model: Any, feature_names: list[str], model_name: str) -> None:
    """Plot the 15 most influential features for the selected model."""
    importance, axis_label = model_feature_importance(model)
    top_indices = np.argsort(importance)[-15:]
    fig, axis = plt.subplots(figsize=(10, 8))
    axis.barh(
        np.asarray(feature_names)[top_indices],
        importance[top_indices],
        color="#3973ac",
    )
    axis.set(
        title=f"Top 15 Features — {model_name}",
        xlabel=axis_label,
        ylabel="Feature",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_best_model(results: pd.DataFrame) -> pd.Series:
    """Rank by malignant recall first, then ROC-AUC as the tie-breaker."""
    ranked_results = results.sort_values(
        ["recall", "roc_auc", "model"],
        ascending=[False, False, True],
        kind="stable",
    )
    return ranked_results.iloc[0]


def save_summary(
    eda_summary: dict[str, Any],
    results: pd.DataFrame,
    best_row: pd.Series,
    test_size: int,
    total_size: int,
    feature_names: list[str],
    best_model: Any,
) -> None:
    """Save a human-readable summary and model metadata alongside the model."""
    summary = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic), scikit-learn",
        "rows": eda_summary["row_count"],
        "features": eda_summary["feature_count"],
        "missing_cells": eda_summary["missing_cells"],
        "duplicate_feature_rows": eda_summary["duplicate_feature_rows"],
        "duplicate_full_rows": eda_summary["duplicate_full_rows"],
        "class_counts": eda_summary["class_counts"],
        "split": {
            "train_rows": total_size - test_size,
            "test_rows": test_size,
            "test_fraction": test_size / total_size,
            "stratified": True,
            "random_state": RANDOM_STATE,
        },
        "positive_class_for_precision_recall_roc_auc": "Malignant",
        "selection_rule": "Highest malignant recall, then highest ROC-AUC",
        "selected_model": str(best_row["model"]),
        "selected_model_metrics": {
            metric: float(best_row[metric])
            for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc")
        },
        "all_model_metrics": results.to_dict(orient="records"),
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    text = [
        "BREAST CANCER WISCONSIN — MODELING SUMMARY",
        "",
        "Educational-use-only medical disclaimer: This project is for learning and "
        "demonstration only. It is not a medical device, does not provide medical "
        "advice, and must not be used to diagnose, treat, or guide decisions about "
        "any person's health. Consult a qualified healthcare professional.",
        "",
        f"Dataset rows: {eda_summary['row_count']}",
        f"Features: {eda_summary['feature_count']}",
        f"Missing cells: {eda_summary['missing_cells']}",
        f"Duplicate feature rows: {eda_summary['duplicate_feature_rows']}",
        f"Duplicate full rows: {eda_summary['duplicate_full_rows']}",
        f"Class counts: {eda_summary['class_counts']}",
        f"Stratified split: {total_size - test_size} train / {test_size} test "
        f"(random_state={RANDOM_STATE})",
        "Positive class for precision, recall, F1, and ROC-AUC: Malignant",
        "Selection rule: highest malignant recall, then highest ROC-AUC",
        f"Selected model: {best_row['model']}",
        "",
        "Test-set metrics:",
    ]
    for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        text.append(f"  {metric}: {best_row[metric]:.4f}")
    text.extend(
        [
            "",
            "Metrics and model selection use the held-out test set for this educational "
            "demonstration; results are not clinical evidence.",
        ]
    )
    (RESULTS_DIR / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")

    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    metadata = {
        "model_name": str(best_row["model"]),
        "feature_names": feature_names,
        "positive_class": "Malignant",
        "selection_rule": "Highest malignant recall, then highest ROC-AUC",
        "metrics": summary["selected_model_metrics"],
    }
    (MODEL_DIR / "best_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main() -> None:
    """Run data export, EDA, leakage-safe modeling, evaluation, and artifact creation."""
    create_output_directories()
    features, target = load_and_export_dataset()
    eda_summary = perform_eda(features, target)

    # Stratification preserves the class proportions in both subsets. The split happens
    # before model fitting, keeping test samples out of training and scaler fitting.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    results, fitted_models = evaluate_models(
        build_models(), x_train, x_test, y_train, y_test
    )
    best_row = select_best_model(results)
    best_name = str(best_row["model"])
    best_model = fitted_models[best_name]["estimator"]

    plot_model_comparison(results)
    plot_confusion_matrices(fitted_models, y_test)
    plot_roc_curves(fitted_models, y_test)
    plot_feature_importance(best_model, features.columns.tolist(), best_name)
    save_summary(
        eda_summary,
        results,
        best_row,
        len(x_test),
        len(features),
        features.columns.tolist(),
        best_model,
    )

    print(f"Dataset: {len(features)} rows, {features.shape[1]} features")
    print(f"Data quality: {eda_summary}")
    print(f"Stratified split: {len(x_train)} train / {len(x_test)} test")
    print("\nTest-set model metrics (positive class: malignant):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected model: {best_name}")
    print(f"Generated CSV, reports, figures, and model under: {PROJECT_ROOT}")


if __name__ == "__main__":
    main()
