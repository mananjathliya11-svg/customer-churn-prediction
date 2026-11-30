# src/feature_selector.py
# Purpose: Rank features by importance using Random Forest
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import os
import sys

# Allow running this file directly from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from src.preprocess import preprocess


def get_feature_importance(X_train, y_train):
    """
    Train a quick Random Forest model to calculate how important
    each feature is for predicting customer churn.
    Returns a DataFrame sorted from highest to lowest importance.
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    importance_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': rf.feature_importances_
    })

    # Sort descending so the top predictors appear first
    importance_df = importance_df.sort_values(
        by='Importance', ascending=False
    ).reset_index(drop=True)

    return importance_df


def save_importance_chart(importance_df, save_path="data/eda_charts/feature_importance.png"):
    """Save a horizontal bar chart of feature importances."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Sort ascending for horizontal bar plot (biggest bar at the top)
    plot_df = importance_df.sort_values(by='Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(plot_df['Feature'], plot_df['Importance'], color='steelblue')
    ax.set_title('Feature Importance Ranking (Random Forest)', fontsize=13, pad=10)
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Feature importance chart saved to '{save_path}'")


def select_top_features(X_train, X_test, y_train, top_n=10):
    """
    Return top_n most important feature names along with filtered DataFrames.
    Useful if we want to train models on only the top features.
    """
    importance_df = get_feature_importance(X_train, y_train)
    top_features = importance_df['Feature'].head(top_n).tolist()

    return top_features, X_train[top_features], X_test[top_features], importance_df


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = preprocess()

    if X_train is not None:
        importance_df = get_feature_importance(X_train, y_train)

        print("\n" + "=" * 45)
        print("  FEATURE IMPORTANCE RANKING")
        print("=" * 45)
        for i, row in importance_df.iterrows():
            print(f"{i+1:2d}. {row['Feature']:<20} {row['Importance']:.4f}")

        save_importance_chart(importance_df)
