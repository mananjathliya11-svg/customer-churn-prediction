# src/eda.py
# Purpose: Exploratory Data Analysis - generate and save charts
# Author: B.Tech Final Year Project - Intelligent Customer Churn Prediction

import os
import sys

# Allow running this file directly from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# All charts will be saved here
SAVE_DIR = "data/eda_charts"


def run_eda(filepath="data/customer_churn.csv"):
    """
    Generate and save 5 EDA charts:
    1. Churn distribution (bar chart)
    2. Churn by Contract Type (stacked bar)
    3. Tenure vs Churn (histogram)
    4. Monthly Charges vs Churn (boxplot)
    5. Correlation Heatmap
    """

    # Create the output folder if it doesn't exist
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load raw CSV directly (we need original text labels for some charts)
    df = pd.read_csv(filepath)

    # Fix TotalCharges column (same fix as preprocess.py)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    print("Generating EDA charts...\n")

    # ----------------------------------------------------------
    # Chart 1: Churn Distribution
    # Shows how many customers stayed vs left overall
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df['Churn'].value_counts()
    bars = ax.bar(['Stayed', 'Churned'], counts.values,
                  color=['steelblue', 'tomato'], edgecolor='white', width=0.5)

    # Add count labels on top of each bar
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                str(val), ha='center', va='bottom', fontweight='bold')

    ax.set_title('Customer Churn Distribution', fontsize=14, pad=12)
    ax.set_xlabel('Status', fontsize=11)
    ax.set_ylabel('Number of Customers', fontsize=11)
    ax.set_ylim(0, counts.max() + 400)
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/churn_distribution.png", dpi=120)
    plt.close()
    print("Chart 1 saved: churn_distribution.png")

    # ----------------------------------------------------------
    # Chart 2: Churn Rate by Contract Type
    # Month-to-month customers are more likely to churn
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ct = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, color=['steelblue', 'tomato'],
            ax=ax, edgecolor='white')
    ax.set_title('Churn Rate by Contract Type', fontsize=14, pad=12)
    ax.set_xlabel('Contract Type', fontsize=11)
    ax.set_ylabel('Percentage (%)', fontsize=11)
    ax.legend(['Stayed', 'Churned'], loc='lower right')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/churn_by_contract.png", dpi=120)
    plt.close()
    print("Chart 2 saved: churn_by_contract.png")

    # ----------------------------------------------------------
    # Chart 3: Tenure Distribution by Churn
    # Newer customers tend to churn more than loyal ones
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    df[df['Churn'] == 'No']['tenure'].hist(
        bins=30, alpha=0.65, color='steelblue', label='Stayed', ax=ax)
    df[df['Churn'] == 'Yes']['tenure'].hist(
        bins=30, alpha=0.65, color='tomato', label='Churned', ax=ax)
    ax.set_title('Tenure Distribution by Churn Status', fontsize=14, pad=12)
    ax.set_xlabel('Tenure (Months)', fontsize=11)
    ax.set_ylabel('Number of Customers', fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/tenure_vs_churn.png", dpi=120)
    plt.close()
    print("Chart 3 saved: tenure_vs_churn.png")

    # ----------------------------------------------------------
    # Chart 4: Monthly Charges vs Churn (Boxplot)
    # Customers who churn typically pay higher monthly charges
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_groups = [
        df[df['Churn'] == 'No']['MonthlyCharges'],
        df[df['Churn'] == 'Yes']['MonthlyCharges']
    ]
    bp = ax.boxplot(churn_groups, tick_labels=['Stayed', 'Churned'], patch_artist=True)
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][1].set_facecolor('tomato')
    for median in bp['medians']:
        median.set(color='white', linewidth=2)
    ax.set_title('Monthly Charges by Churn Status', fontsize=14, pad=12)
    ax.set_xlabel('Churn Status', fontsize=11)
    ax.set_ylabel('Monthly Charges ($)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/monthly_charges_vs_churn.png", dpi=120)
    plt.close()
    print("Chart 4 saved: monthly_charges_vs_churn.png")

    # ----------------------------------------------------------
    # Chart 5: Correlation Heatmap (numeric columns only)
    # Shows which features are strongly related to each other
    # ----------------------------------------------------------
    df_num = df.copy()
    df_num['Churn'] = df_num['Churn'].map({'Yes': 1, 'No': 0})
    numeric_df = df_num.select_dtypes(include='number')

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        linewidths=0.5,
        ax=ax
    )
    ax.set_title('Feature Correlation Heatmap', fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()
    print("Chart 5 saved: correlation_heatmap.png")

    print(f"\nAll 5 charts saved to '{SAVE_DIR}/'")
    return SAVE_DIR


# Run directly to test
if __name__ == "__main__":
    run_eda()
