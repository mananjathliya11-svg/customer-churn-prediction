# src/predict.py
# Purpose: Predict churn and probability for one customer or an uploaded CSV
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import os
import sys
import sqlite3
from datetime import datetime

# Allow running this file directly from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.joblib"
DB_PATH = "data/predictions.db"


def load_model_bundle(model_path=MODEL_PATH):
    """Load the saved model bundle (model, scaler, encoders, feature names)."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. Run src/evaluate.py first."
        )
    return joblib.load(model_path)


def _prepare_dataframe(df_raw, bundle):
    """
    Apply the same cleaning, encoding, and scaling steps used during training.
    """
    df = df_raw.copy()

    # Drop ID or target column if present in uploaded data
    for drop_col in ['customerID', 'Churn']:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])

    # Fix TotalCharges if it came in as text/blank
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)

    # Encode binary columns (Yes/No, Male/Female)
    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(binary_map).fillna(0).astype(int)

    # Encode remaining categorical columns using the saved LabelEncoders
    encoders = bundle['encoders']
    for col, le in encoders.items():
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            # Map unseen labels safely to the first known class
            known_classes = set(le.classes_)
            df[col] = df[col].apply(
                lambda val: val if val in known_classes else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    # Reorder columns to match training order exactly
    feature_names = bundle['feature_names']
    df = df[feature_names]

    # Scale features using the saved StandardScaler
    scaled_array = bundle['scaler'].transform(df)
    return pd.DataFrame(scaled_array, columns=feature_names)


def get_risk_level(prob):
    """Convert churn probability (0 to 1) into a simple risk label."""
    if prob >= 0.70:
        return "High Risk"
    elif prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def predict_customer(customer_data, model_path=MODEL_PATH):
    """
    Predict churn for a single customer (passed as a Python dict).
    Returns a dict with prediction ('Yes'/'No'), probability, and risk level.
    """
    bundle = load_model_bundle(model_path)
    df_input = pd.DataFrame([customer_data])
    X_ready = _prepare_dataframe(df_input, bundle)

    model = bundle['model']
    pred_label = int(model.predict(X_ready)[0])
    churn_prob = float(model.predict_proba(X_ready)[0][1])

    return {
        "churn": "Yes" if pred_label == 1 else "No",
        "probability": round(churn_prob * 100, 2),
        "risk_level": get_risk_level(churn_prob),
        "model_used": bundle.get("model_name", "Saved Model"),
    }


def predict_batch(df_raw, model_path=MODEL_PATH):
    """
    Predict churn for a full uploaded DataFrame (used on the web dashboard).
    Returns a copy of df_raw with prediction columns added.
    """
    bundle = load_model_bundle(model_path)
    X_ready = _prepare_dataframe(df_raw, bundle)

    model = bundle['model']
    preds = model.predict(X_ready)
    probs = model.predict_proba(X_ready)[:, 1]

    result_df = df_raw.copy()
    result_df["Predicted_Churn"] = ["Yes" if p == 1 else "No" for p in preds]
    result_df["Churn_Probability_%"] = [round(float(pr) * 100, 2) for pr in probs]
    result_df["Risk_Level"] = [get_risk_level(float(pr)) for pr in probs]
    return result_df


def log_prediction(customer_data, result, db_path=DB_PATH):
    """Optionally save single customer predictions to a local SQLite database."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            tenure INTEGER,
            monthly_charges REAL,
            contract TEXT,
            predicted_churn TEXT,
            probability REAL,
            risk_level TEXT
        )
    """)
    cursor.execute("""
        INSERT INTO prediction_logs
        (timestamp, tenure, monthly_charges, contract, predicted_churn, probability, risk_level)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        int(customer_data.get("tenure", 0)),
        float(customer_data.get("MonthlyCharges", 0.0)),
        str(customer_data.get("Contract", "")),
        result["churn"],
        result["probability"],
        result["risk_level"],
    ))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    # Sample high-risk customer (short tenure, month-to-month, fiber optic, high bill)
    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.50,
        "TotalCharges": 179.00,
    }

    result = predict_customer(sample_customer)
    log_prediction(sample_customer, result)

    print("=" * 45)
    print("  SINGLE CUSTOMER CHURN PREDICTION")
    print("=" * 45)
    print(f"  Model Used        : {result['model_used']}")
    print(f"  Predicted Churn   : {result['churn']}")
    print(f"  Churn Probability : {result['probability']}%")
    print(f"  Risk Level        : {result['risk_level']}")
    print("=" * 45)
