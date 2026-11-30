# Intelligent Customer Churn Prediction and Retention Analytics System

A B.Tech Final-Year Machine Learning project that predicts whether a telecom customer is likely to leave (churn), compares multiple classification models, and provides an interactive **Streamlit web dashboard** for insights, single-customer prediction, retention suggestions, and batch CSV predictions.

---

## Project Structure

```text
churn-prediction/
├── data/
│   ├── customer_churn.csv       # IBM Telco Customer Churn dataset (7,043 rows)
│   └── eda_charts/              # Generated EDA & evaluation charts (.png)
├── models/
│   ├── churn_model.joblib       # Saved best model bundle (model + scaler + encoders)
│   └── model_results.csv        # Test metrics comparison table
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Load dataset and display summary
│   ├── preprocess.py            # Cleaning, encoding, scaling, 80/20 split
│   ├── eda.py                   # Exploratory Data Analysis charts
│   ├── feature_selector.py      # Random Forest feature importance ranking
│   ├── train_models.py          # Train Logistic Regression, Decision Tree, Random Forest
│   ├── evaluate.py              # Evaluate metrics, confusion matrices, save best model
│   ├── predict.py               # Single & batch prediction + optional SQLite logging
│   └── universal_churn.py       # Auto-ML pipeline for ANY company CSV/TSV/JSON dataset
├── app.py                       # Streamlit web app (Telco + Universal Any-Company Mode)
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Dashboard:** Streamlit
- **Logging (Optional):** SQLite (`sqlite3`)

---

## Model Evaluation Results (Test Set: 1,409 Customers)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Logistic Regression (Best)** | **81.55%** | **67.71%** | 57.91% | **62.43%** |
| Decision Tree (`max_depth=6`) | 79.91% | 62.93% | **58.71%** | 60.75% |
| Random Forest (`n_estimators=100`) | 79.56% | 65.80% | 47.45% | 55.14% |

---

## How to Run Locally (Windows)

1. **Activate virtual environment:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. **Run pipeline scripts (optional if `models/churn_model.joblib` already exists):**
   ```powershell
   python src/data_loader.py
   python src/preprocess.py
   python src/eda.py
   python src/feature_selector.py
   python src/evaluate.py
   python src/predict.py
   ```
3. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## How to Deploy Online for Free (Streamlit Community Cloud)

So anyone can access your project online and upload their own CSV data:

1. **Create a GitHub repository** (e.g., `customer-churn-prediction`) and push this project folder (`.gitignore` already excludes `venv/`).
   - Make sure `app.py`, `requirements.txt`, `src/`, `data/customer_churn.csv`, `data/eda_charts/`, and `models/` are included in the repository.
2. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** — in 1–2 minutes you will get a public `.streamlit.app` link anyone can open from any browser or phone.

---

## Screenshots Checklist for B.Tech Project Report

Capture these screenshots while running the app and scripts for your report/PPT:

- [ ] **Terminal Output:** `python src/data_loader.py` (Dataset shape & summary)
- [ ] **Terminal Output:** `python src/evaluate.py` (Model comparison table & confusion matrices)
- [ ] **Dashboard — Overview:** KPI cards & dataset preview
- [ ] **Dashboard — EDA & Insights:** Churn distribution, Contract type, Tenure, Monthly Charges, Heatmap & Feature Importance
- [ ] **Dashboard — Model Results:** Accuracy/F1 table + Model comparison bar chart + Confusion matrices
- [ ] **Dashboard — Single Customer Prediction:** High-risk sample prediction + probability bar + retention recommendations
- [ ] **Dashboard — Batch CSV Prediction:** Uploaded CSV results table + Download Predictions button
- [ ] **Live Web URL:** Browser screenshot showing the deployed `.streamlit.app` website
