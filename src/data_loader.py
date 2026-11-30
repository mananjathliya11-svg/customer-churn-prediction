# src/data_loader.py
# Purpose: Load the dataset and show a basic summary
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import pandas as pd
import os


def load_data(filepath="data/customer_churn.csv"):
    """
    Load the CSV dataset from the given path.
    Returns a pandas DataFrame, or None if file not found.
    """

    # Check if file actually exists before trying to load
    if not os.path.exists(filepath):
        print(f"ERROR: File not found at '{filepath}'")
        print("Make sure customer_churn.csv is inside the data/ folder.")
        return None

    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    return df


def show_summary(df):
    """
    Print a readable summary of the dataset:
    - First 5 rows
    - Column names and data types
    - Missing value count per column
    - Basic statistics for numeric columns
    """

    print("=" * 55)
    print("  FIRST 5 ROWS OF THE DATASET")
    print("=" * 55)
    print(df.head())

    print("\n" + "=" * 55)
    print("  COLUMN NAMES & DATA TYPES")
    print("=" * 55)
    print(df.dtypes)

    print("\n" + "=" * 55)
    print("  MISSING VALUES PER COLUMN")
    print("=" * 55)
    missing = df.isnull().sum()
    # Only show columns that actually have missing values
    if missing.sum() == 0:
        print("No missing values found! Dataset is clean.")
    else:
        print(missing[missing > 0])

    print("\n" + "=" * 55)
    print("  BASIC STATISTICS (Numeric Columns)")
    print("=" * 55)
    print(df.describe())

    print("\n" + "=" * 55)
    print("  CHURN DISTRIBUTION")
    print("=" * 55)
    # Show how many customers churned vs stayed
    print(df['Churn'].value_counts())
    print(f"\nChurn Rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.2f}%")


# This block runs only when you execute this file directly
# e.g. python src/data_loader.py
if __name__ == "__main__":
    df = load_data()
    if df is not None:
        show_summary(df)
