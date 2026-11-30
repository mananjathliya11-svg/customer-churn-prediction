# src/evaluate.py
# Purpose: Evaluate all 3 models, compare metrics, and save the best model
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import os
import sys

# Allow running this file directly from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from src.train_models import run_training_pipeline

MODEL_PATH = "models/churn_model.joblib"
RESULTS_CSV = "models/model_results.csv"
CHART_DIR = "data/eda_charts"


def build_label_encoders(filepath="data/customer_churn.csv"):
    """
    Build per-column LabelEncoders matching preprocess.py so predict.py
    and the web app can encode new customer inputs the exact same way.
    """
    df = pd.read_csv(filepath)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df = df.drop(columns=['customerID'])

    binary_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService',
        'PaperlessBilling', 'Churn'
    ]
    cat_cols = [
        col for col in df.columns
        if col not in binary_cols and not pd.api.types.is_numeric_dtype(df[col])
    ]

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(df[col])
        encoders[col] = le
    return encoders


def evaluate_models(trained_models, X_test, y_test):
    """
    Compute Accuracy, Precision, Recall, F1-Score, and Confusion Matrix
    for each trained model.
    Returns (results_df, confusion_matrices_dict).
    """
    rows = []
    cms = {}

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        rows.append({
            "Model": name,
            "Accuracy": round(acc * 100, 2),
            "Precision": round(prec * 100, 2),
            "Recall": round(rec * 100, 2),
            "F1-Score": round(f1 * 100, 2),
        })
        cms[name] = cm

    results_df = pd.DataFrame(rows)
    return results_df, cms


def save_evaluation_charts(results_df, cms):
    """Save model comparison bar chart and confusion matrix heatmaps."""
    os.makedirs(CHART_DIR, exist_ok=True)

    # 1. Model Comparison Bar Chart
    ax = results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score"]].plot(
        kind="bar", figsize=(9, 5), colormap="Set2", edgecolor="white"
    )
    ax.set_title("Model Performance Comparison (%)", fontsize=14, pad=12)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/model_comparison.png", dpi=120)
    plt.close()

    # 2. Confusion Matrices Side-by-Side
    fig, axes = plt.subplots(1, len(cms), figsize=(14, 4))
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Stayed", "Churned"],
            yticklabels=["Stayed", "Churned"],
            ax=ax
        )
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices Comparison", fontsize=13, y=1.03)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/confusion_matrices.png", dpi=120, bbox_inches="tight")
    plt.close()


def run_evaluation(filepath="data/customer_churn.csv"):
    """Train, evaluate, pick the best model (by F1-Score), and save it."""
    trained_models, X_train, X_test, y_train, y_test, scaler = run_training_pipeline(filepath)
    if trained_models is None:
        return None, None

    results_df, cms = evaluate_models(trained_models, X_test, y_test)

    print("\n" + "=" * 62)
    print("  MODEL EVALUATION COMPARISON (Test Set = 1,409 customers)")
    print("=" * 62)
    print(results_df.to_string(index=False))

    print("\n" + "=" * 62)
    print("  CONFUSION MATRICES (Rows=Actual, Cols=Predicted)")
    print("=" * 62)
    for name, cm in cms.items():
        print(f"\n{name}:")
        print(cm)

    # Pick best model using F1-Score (best balance of precision & recall for churn)
    best_row = results_df.loc[results_df["F1-Score"].idxmax()]
    best_name = best_row["Model"]
    best_model = trained_models[best_name]

    # Save charts and results CSV
    save_evaluation_charts(results_df, cms)
    os.makedirs("models", exist_ok=True)
    results_df.to_csv(RESULTS_CSV, index=False)

    # Bundle the best model with scaler, encoders, and feature order
    encoders = build_label_encoders(filepath)
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler,
        "encoders": encoders,
        "feature_names": list(X_train.columns),
        "metrics": results_df.to_dict(orient="records"),
    }
    joblib.dump(bundle, MODEL_PATH)

    print("\n" + "=" * 62)
    print(f"  BEST MODEL SELECTED: {best_name}")
    print(f"  Accuracy: {best_row['Accuracy']}% | F1-Score: {best_row['F1-Score']}%")
    print(f"  Saved model bundle to '{MODEL_PATH}'")
    print("=" * 62)

    return results_df, best_name


if __name__ == "__main__":
    run_evaluation()
