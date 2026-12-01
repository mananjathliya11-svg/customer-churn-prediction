# ChurnGuard AI — Intelligent Customer Churn Prediction & Retention Analytics

A full-stack Machine Learning web application that predicts whether customers will churn, compares multiple classification models, and supports **both** the IBM Telco benchmark and **Universal Any-Company Mode** (Spotify, Banking, SaaS, E-commerce) in CSV, TSV, or JSON format.

---

## Architecture

- **Frontend (Vercel `*.vercel.app`):** Modern HTML5 / CSS3 / JavaScript web app (`frontend/`)
  - **Public Pages (No Login Required):** Overview KPIs, EDA & Insights charts, Model Comparison results
  - **Protected Features (Sign Up / Login / Profile):** Telco Single & Batch Predictor, Universal Any-Company Auto-ML Trainer & Predictor, User Profile & Prediction History
- **REST API Backend (Render / Local):** FastAPI (`api.py`) + SQLite user auth (`PBKDF2-HMAC-SHA256`) + Scikit-learn ML pipeline (`src/`)
- **Optional Local Dashboard:** Streamlit UI (`app.py`)

---

## Project Structure

```text
churn-prediction/
├── frontend/                  # Vercel static website
│   ├── index.html
│   ├── styles.css
│   ├── config.js              # Set deployed Render API URL here
│   ├── app.js
│   └── assets/charts/         # Public EDA & model evaluation charts
├── src/                       # Modular ML pipeline
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── eda.py
│   ├── feature_selector.py
│   ├── train_models.py
│   ├── evaluate.py
│   ├── predict.py
│   └── universal_churn.py
├── data/
│   ├── customer_churn.csv
│   └── eda_charts/
├── models/
│   ├── churn_model.joblib
│   └── model_results.csv
├── api.py                     # FastAPI REST backend + local static server
├── app.py                     # Streamlit dashboard (optional)
├── vercel.json                # Vercel configuration (serves frontend/)
├── render.yaml                # Render deployment blueprint for api.py
├── requirements.txt
└── requirements-api.txt
```

---

## Model Evaluation Results (Telco Test Set: 1,409 Customers)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Logistic Regression (Best)** | **81.55%** | **67.71%** | 57.91% | **62.43%** |
| Decision Tree (`max_depth=6`) | 79.91% | 62.93% | **58.71%** | 60.75% |
| Random Forest (`n_estimators=100`) | 79.56% | 65.80% | 47.45% | 55.14% |

---

## How to Run Locally (Windows)

```powershell
.\venv\Scripts\Activate.ps1
python api.py
```
Then open **http://127.0.0.1:8000** in your browser. Both the frontend website and the REST API run together automatically.

---

## How to Deploy Online (Vercel Frontend + Render API)

### Step 1: Push Latest Code to GitHub
```powershell
git add .
git commit -m "Add Vercel frontend, FastAPI backend, and user authentication"
git push
```

### Step 2: Deploy Python ML API on Render (Free)
1. Go to **[render.com](https://render.com/)** and sign in with GitHub.
2. Click **New +** → **Web Service** (or **Blueprint** to auto-read `render.yaml`).
3. Select your `customer-churn-prediction` repo:
   - **Build Command:** `pip install -r requirements-api.txt`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
4. Copy your live Render API URL (e.g., `https://churnguard-api.onrender.com`).

### Step 3: Deploy Website on Vercel (`*.vercel.app`)
1. Paste your Render API URL into `frontend/config.js` (`RENDER_API_URL`) and push to GitHub (or configure it anytime inside the website's top-right **Connect API** button).
2. Go to **[vercel.com](https://vercel.com/)** → sign in with GitHub → **Add New Project**.
3. Import `customer-churn-prediction` (`vercel.json` is already configured to serve `frontend/`) and click **Deploy**.
4. Your website is now live on `https://your-project.vercel.app`!
