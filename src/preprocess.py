# src/preprocess.py
# Purpose: Clean, encode, scale and split the dataset for ML training
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import pandas as pd
import numpy as np
import sys
import os

# Make sure Python can find the 'src' package when running this file directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from src.data_loader import load_data


def preprocess(filepath="data/customer_churn.csv"):
    """
    Full preprocessing pipeline:
    1. Fix TotalCharges column (stored as string)
    2. Drop customerID (not useful)
    3. Encode binary Yes/No columns to 1/0
    4. Label encode remaining categorical columns
    5. Separate features (X) and target (y)
    6. Scale numeric features using StandardScaler
    7. Split into 80% train and 20% test sets

    Returns: X_train, X_test, y_train, y_test, scaler
    """

    df = load_data(filepath)
    if df is None:
        return None, None, None, None, None

    # -------------------------------------------------------
    # Step 1: Fix TotalCharges
    # It's stored as a string and some rows have blank spaces
    # pd.to_numeric with errors='coerce' turns blanks into NaN
    # -------------------------------------------------------
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    blank_count = df['TotalCharges'].isnull().sum()
    if blank_count > 0:
        print(f"Found {blank_count} blank TotalCharges rows — filling with 0")
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # -------------------------------------------------------
    # Step 2: Drop customerID — it's just a label, not useful
    # -------------------------------------------------------
    df.drop(columns=['customerID'], inplace=True)

    # -------------------------------------------------------
    # Step 3: Encode binary Yes/No and Male/Female columns to 1/0
    # -------------------------------------------------------
    binary_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService',
        'PaperlessBilling', 'Churn'
    ]
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0})

    # -------------------------------------------------------
    # Step 4: Label encode remaining categorical (text) columns
    # e.g. InternetService has: DSL, Fiber optic, No
    # -------------------------------------------------------
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    if cat_cols:
        print(f"Label encoding columns: {cat_cols}")
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    # -------------------------------------------------------
    # Step 5: Separate features (X) and target label (y)
    # X = everything except Churn
    # y = Churn column (what we want to predict)
    # -------------------------------------------------------
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # -------------------------------------------------------
    # Step 6: Scale numeric features to the same range
    # StandardScaler: mean=0, std=1 for each column
    # -------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    # -------------------------------------------------------
    # Step 7: Train/Test Split — 80% train, 20% test
    # random_state=42 ensures same split every time we run
    # -------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print("\nPreprocessing complete!")
    print(f"  Training samples  : {X_train.shape[0]}")
    print(f"  Testing  samples  : {X_test.shape[0]}")
    print(f"  Number of features: {X_train.shape[1]}")
    print(f"\nFeatures used for training:")
    print(f"  {list(X.columns)}")

    return X_train, X_test, y_train, y_test, scaler


# Run this file directly to test preprocessing
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = preprocess()
