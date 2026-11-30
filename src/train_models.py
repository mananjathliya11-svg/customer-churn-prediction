# src/train_models.py
# Purpose: Train Logistic Regression, Decision Tree, and Random Forest models
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import os
import sys

# Allow running this file directly from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from src.preprocess import preprocess


def train_models(X_train, y_train):
    """
    Train the 3 classification models on the training data.
    Returns a dictionary mapping model name -> trained model object.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    print("\nTraining models...")
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_acc = model.score(X_train, y_train) * 100
        print(f"  [OK] {name:<22} | Training Accuracy: {train_acc:.2f}%")
        trained_models[name] = model

    return trained_models


def run_training_pipeline(filepath="data/customer_churn.csv"):
    """Load, preprocess, and train all 3 models in one call."""
    X_train, X_test, y_train, y_test, scaler = preprocess(filepath)
    if X_train is None:
        return None, None, None, None, None, None

    trained_models = train_models(X_train, y_train)
    return trained_models, X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    trained_models, X_train, X_test, y_train, y_test, scaler = run_training_pipeline()
    if trained_models:
        print("\nAll 3 models trained successfully!")
