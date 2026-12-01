# api.py
# Purpose: FastAPI REST Backend for ChurnGuard AI (Vercel Frontend + Render/Local API)
# Includes SQLite User Auth (Sign Up, Login, Profile, History), Public Analytics,
# Protected Telco Prediction, and Protected Universal Any-Company Auto-ML.

import hashlib
import hmac
import io
import os
import secrets
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.data_loader import load_data
from src.evaluate import run_evaluation
from src.predict import MODEL_PATH, load_model_bundle, predict_batch, predict_customer
from src.universal_churn import (
    detect_id_columns,
    generate_spotify_demo_df,
    load_uploaded_file,
    predict_universal_batch,
    predict_universal_single,
    train_universal_models,
)

DATA_PATH = "data/customer_churn.csv"
RESULTS_PATH = "models/model_results.csv"
DB_PATH = os.environ.get("CHURNGUARD_DB_PATH", "data/predictions.db")

app = FastAPI(
    title="ChurnGuard AI API",
    description="REST API for Intelligent Customer Churn Prediction & Retention Analytics",
    version="2.0.0",
)

# Allow Vercel frontend & local dev origins to call the API cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for Universal Mode uploaded datasets & trained custom models
# Keyed by ID and verified against user_id for isolation.
UNIVERSAL_DATASETS: Dict[str, Dict[str, Any]] = {}
UNIVERSAL_MODELS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------
# Database & Auth Helpers (SQLite + PBKDF2 Salted Hashing)
# ---------------------------------------------------------
def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            company TEXT DEFAULT '',
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            mode TEXT NOT NULL,
            summary TEXT NOT NULL,
            predicted_churn TEXT NOT NULL,
            probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
        """
    )
    conn.commit()
    conn.close()


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return hmac.compare_digest(actual, expected_digest)


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    conn = get_db()
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
        (token, user_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()
    return token


def get_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Authentication required. Please log in first.")
    token = authorization.split(" ", 1)[1].strip()
    conn = get_db()
    row = conn.execute(
        """
        SELECT u.id, u.full_name, u.email, u.company, u.created_at
        FROM sessions s
        JOIN users u ON u.id = s.user_id
        WHERE s.token = ?
        """,
        (token,),
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please log in again.")
    return dict(row)


def record_user_prediction(user_id: int, mode: str, summary: str, churn: str, prob: float, risk: str):
    conn = get_db()
    conn.execute(
        """
        INSERT INTO user_predictions (user_id, mode, summary, predicted_churn, probability, risk_level, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            mode,
            summary,
            churn,
            float(prob),
            risk,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()


def get_retention_tips(customer: Dict[str, Any], prob_pct: float) -> List[str]:
    tips = []
    if customer.get("Contract") == "Month-to-month":
        tips.append("Offer a 1-year or 2-year contract discount (e.g., 15% off) to lock in retention.")
    if int(customer.get("tenure", 0)) < 12:
        tips.append("Customer is in the early onboarding window (< 12 months). Assign proactive check-in support.")
    if customer.get("OnlineSecurity") == "No" and customer.get("InternetService") != "No":
        tips.append("Bundle free or discounted Online Security for 3 months to increase stickiness.")
    if customer.get("TechSupport") == "No" and customer.get("InternetService") != "No":
        tips.append("Provide priority Tech Support trial to reduce service frustration.")
    if customer.get("PaymentMethod") == "Electronic check":
        tips.append("Encourage switching to auto-pay (bank transfer or credit card) with a small bill credit.")
    if float(customer.get("MonthlyCharges", 0)) > 75:
        tips.append("Review current plan and suggest a better-value loyalty tier to reduce bill shock.")

    if not tips:
        if prob_pct >= 40:
            tips.append("Schedule a customer satisfaction call and offer a loyalty reward.")
        else:
            tips.append("Customer appears stable. Continue standard engagement and loyalty perks.")
    return tips


@app.on_event("startup")
def on_startup():
    init_db()
    if not os.path.exists(MODEL_PATH):
        run_evaluation(DATA_PATH)


# ---------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------
class SignupRequest(BaseModel):
    full_name: str
    email: str
    password: str
    company: str = ""


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    full_name: str
    company: str = ""


class TelcoCustomerRequest(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class UniversalTrainRequest(BaseModel):
    dataset_id: str
    target_col: str
    positive_label: str
    drop_cols: List[str] = []


class UniversalPredictOneRequest(BaseModel):
    model_id: str
    inputs: Dict[str, Any]


# ---------------------------------------------------------
# Public Endpoints (Accessible without logging in)
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "service": "ChurnGuard AI API"}


@app.get("/api/overview")
def public_overview():
    df = load_data(DATA_PATH)
    if df is None:
        raise HTTPException(status_code=404, detail="Benchmark dataset not found.")

    df_clean = df.copy()
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce").fillna(0)
    total = int(len(df_clean))
    churned = int((df_clean["Churn"] == "Yes").sum())
    retained = int((df_clean["Churn"] == "No").sum())

    return {
        "kpis": {
            "total_customers": total,
            "churned_customers": churned,
            "retained_customers": retained,
            "churn_rate": round((churned / total) * 100, 2),
            "avg_monthly_charges": round(float(df_clean["MonthlyCharges"].mean()), 2),
        },
        "sample_rows": df_clean.head(12).to_dict(orient="records"),
    }


@app.get("/api/models")
def public_models():
    bundle = load_model_bundle(MODEL_PATH)
    if os.path.exists(RESULTS_PATH):
        results = pd.read_csv(RESULTS_PATH).to_dict(orient="records")
    else:
        results = bundle.get("metrics", [])
    return {
        "best_model": bundle.get("model_name", "Logistic Regression"),
        "results": results,
    }


@app.get("/api/telco-template")
def download_telco_template():
    df = load_data(DATA_PATH)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    csv_text = df.drop(columns=["Churn"]).head(20).to_csv(index=False)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_telco_template.csv"},
    )


# ---------------------------------------------------------
# Auth & Profile Endpoints
# ---------------------------------------------------------
@app.post("/api/auth/signup")
def signup(payload: SignupRequest):
    email = payload.email.strip().lower()
    full_name = payload.full_name.strip()
    if not full_name or "@" not in email:
        raise HTTPException(status_code=400, detail="Please enter a valid name and email address.")
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters long.")

    conn = get_db()
    existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if existing:
        conn.close()
        raise HTTPException(status_code=409, detail="An account with this email already exists. Please log in.")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute(
        "INSERT INTO users (full_name, email, company, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
        (full_name, email, payload.company.strip(), hash_password(payload.password), now),
    )
    user_id = cur.lastrowid
    conn.commit()
    user_row = conn.execute(
        "SELECT id, full_name, email, company, created_at FROM users WHERE id = ?", (user_id,)
    ).fetchone()
    conn.close()

    token = create_session(user_id)
    return {"token": token, "user": dict(user_row)}


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    email = payload.email.strip().lower()
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()

    if not row or not verify_password(payload.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_session(row["id"])
    return {
        "token": token,
        "user": {
            "id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "company": row["company"],
            "created_at": row["created_at"],
        },
    }


@app.get("/api/auth/me")
def get_profile(user: dict = Depends(get_current_user)):
    conn = get_db()
    logs = conn.execute(
        """
        SELECT id, mode, summary, predicted_churn, probability, risk_level, created_at
        FROM user_predictions
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 25
        """,
        (user["id"],),
    ).fetchall()
    stats_row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_predictions,
            SUM(CASE WHEN risk_level = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count
        FROM user_predictions
        WHERE user_id = ?
        """,
        (user["id"],),
    ).fetchone()
    conn.close()

    return {
        "user": user,
        "stats": {
            "total_predictions": int(stats_row["total_predictions"] or 0),
            "high_risk_count": int(stats_row["high_risk_count"] or 0),
        },
        "history": [dict(r) for r in logs],
    }


@app.put("/api/auth/profile")
def update_profile(payload: ProfileUpdateRequest, user: dict = Depends(get_current_user)):
    full_name = payload.full_name.strip()
    if not full_name:
        raise HTTPException(status_code=400, detail="Full name cannot be empty.")

    conn = get_db()
    conn.execute(
        "UPDATE users SET full_name = ?, company = ? WHERE id = ?",
        (full_name, payload.company.strip(), user["id"]),
    )
    conn.commit()
    updated = conn.execute(
        "SELECT id, full_name, email, company, created_at FROM users WHERE id = ?",
        (user["id"],),
    ).fetchone()
    conn.close()
    return {"user": dict(updated)}


@app.post("/api/auth/logout")
def logout(authorization: Optional[str] = Header(default=None)):
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1].strip()
        conn = get_db()
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()
        conn.close()
    return {"status": "logged_out"}


# ---------------------------------------------------------
# Protected Prediction Endpoints (Login Required)
# ---------------------------------------------------------
@app.post("/api/predict/telco")
def api_predict_telco(payload: TelcoCustomerRequest, user: dict = Depends(get_current_user)):
    customer_dict = payload.model_dump()
    result = predict_customer(customer_dict)
    tips = get_retention_tips(customer_dict, result["probability"])

    summary = f"Tenure {customer_dict['tenure']}m • {customer_dict['Contract']} • ${customer_dict['MonthlyCharges']:.2f}/mo"
    record_user_prediction(
        user["id"],
        "Telco Single",
        summary,
        result["churn"],
        result["probability"],
        result["risk_level"],
    )

    return {**result, "retention_tips": tips}


@app.post("/api/predict/telco-batch")
async def api_predict_telco_batch(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    raw_bytes = await file.read()
    try:
        df_in = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read CSV file: {e}")

    bundle = load_model_bundle(MODEL_PATH)
    missing = sorted(set(bundle["feature_names"]) - set(df_in.columns))
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing Telco columns: {missing}. Use 'Any Company (Universal)' mode for custom datasets.",
        )

    out_df = predict_batch(df_in)
    churn_yes = int((out_df["Predicted_Churn"] == "Yes").sum())
    high_risk = int((out_df["Risk_Level"] == "High Risk").sum())
    avg_prob = round(float(out_df["Churn_Probability_%"].mean()), 2) if len(out_df) else 0.0

    record_user_prediction(
        user["id"],
        "Telco Batch",
        f"{file.filename} ({len(out_df)} rows)",
        f"{churn_yes} Churned",
        avg_prob,
        f"{high_risk} High Risk",
    )

    return {
        "rows_processed": int(len(out_df)),
        "predicted_churn_count": churn_yes,
        "high_risk_count": high_risk,
        "preview": out_df.head(40).fillna("").to_dict(orient="records"),
        "csv_output": out_df.to_csv(index=False),
    }


# ---------------------------------------------------------
# Protected Universal Mode Endpoints (Any Company / Spotify)
# ---------------------------------------------------------
def _guess_target_and_positive(df: pd.DataFrame):
    cols = list(df.columns)
    target_col = cols[-1]
    for col in cols:
        if any(k in col.lower() for k in ["churn", "left", "cancel", "exit", "attrition"]):
            target_col = col
            break

    unique_vals = [str(v) for v in df[target_col].dropna().unique().tolist()]
    positive_label = unique_vals[0] if unique_vals else "Yes"
    for val in unique_vals:
        if val.lower() in ["yes", "1", "true", "churn", "churned", "cancelled", "left"]:
            positive_label = val
            break
    return target_col, unique_vals, positive_label


@app.post("/api/universal/preview")
async def api_universal_preview(
    demo: Optional[str] = Form(default=None),
    file_format: str = Form(default="Auto-detect"),
    file: Optional[UploadFile] = File(default=None),
    user: dict = Depends(get_current_user),
):
    if demo == "spotify":
        df = generate_spotify_demo_df()
        source_name = "Spotify Streaming Demo (600 subscribers)"
    elif demo == "telco":
        df = load_data(DATA_PATH)
        source_name = "IBM Telco Benchmark (7,043 customers)"
    elif file is not None:
        raw_bytes = await file.read()
        buf = io.BytesIO(raw_bytes)
        buf.name = file.filename or "upload.csv"
        try:
            df = load_uploaded_file(buf, file_format)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not parse uploaded file: {e}")
        source_name = file.filename
    else:
        raise HTTPException(status_code=400, detail="Upload a file or select a demo dataset.")

    if df is None or df.empty or df.shape[1] < 2:
        raise HTTPException(status_code=400, detail="Dataset needs at least 2 columns and 10+ rows.")

    dataset_id = uuid.uuid4().hex
    UNIVERSAL_DATASETS[dataset_id] = {"user_id": user["id"], "df": df, "source_name": source_name}

    # Cap in-memory cache cleanly
    if len(UNIVERSAL_DATASETS) > 40:
        oldest_key = next(iter(UNIVERSAL_DATASETS))
        UNIVERSAL_DATASETS.pop(oldest_key, None)

    target_guess, unique_vals, pos_guess = _guess_target_and_positive(df)
    id_guesses = detect_id_columns(df, target_col=target_guess)

    col_unique_map = {
        col: [str(v) for v in df[col].dropna().unique().tolist()[:30]]
        for col in df.columns
    }

    return {
        "dataset_id": dataset_id,
        "source_name": source_name,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "target_guess": target_guess,
        "positive_guess": pos_guess,
        "unique_values": col_unique_map,
        "id_guesses": id_guesses,
        "preview": df.head(10).fillna("").to_dict(orient="records"),
    }


@app.post("/api/universal/train")
def api_universal_train(payload: UniversalTrainRequest, user: dict = Depends(get_current_user)):
    entry = UNIVERSAL_DATASETS.get(payload.dataset_id)
    if not entry or entry["user_id"] != user["id"]:
        raise HTTPException(status_code=404, detail="Uploaded dataset session expired. Please load the dataset again.")

    try:
        trained = train_universal_models(
            entry["df"], payload.target_col, payload.positive_label, drop_cols=payload.drop_cols
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    model_id = uuid.uuid4().hex
    UNIVERSAL_MODELS[model_id] = {
        "user_id": user["id"],
        "pipeline": trained["best_pipeline"],
        "best_name": trained["best_name"],
        "feature_names": trained["feature_names"],
        "source_name": entry["source_name"],
    }

    if len(UNIVERSAL_MODELS) > 40:
        oldest_key = next(iter(UNIVERSAL_MODELS))
        UNIVERSAL_MODELS.pop(oldest_key, None)

    return {
        "model_id": model_id,
        "best_name": trained["best_name"],
        "churn_rate": trained["churn_rate"],
        "train_count": trained["train_count"],
        "test_count": trained["test_count"],
        "results": trained["results_df"].to_dict(orient="records"),
        "importance": trained["importance_df"].head(10).to_dict(orient="records"),
        "feature_names": trained["feature_names"],
        "feature_schema": trained["feature_schema"],
    }


@app.post("/api/universal/predict-one")
def api_universal_predict_one(payload: UniversalPredictOneRequest, user: dict = Depends(get_current_user)):
    entry = UNIVERSAL_MODELS.get(payload.model_id)
    if not entry or entry["user_id"] != user["id"]:
        raise HTTPException(status_code=404, detail="Trained model session expired. Please train the dataset again.")

    out = predict_universal_single(entry["pipeline"], entry["feature_names"], payload.inputs)
    record_user_prediction(
        user["id"],
        f"Custom ({entry['source_name']})",
        f"{entry['best_name']} • {len(entry['feature_names'])} features",
        out["churn"],
        out["probability"],
        out["risk_level"],
    )
    return {**out, "model_used": entry["best_name"]}


@app.post("/api/universal/predict-batch")
async def api_universal_predict_batch(
    model_id: str = Form(...),
    file_format: str = Form(default="Auto-detect"),
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    entry = UNIVERSAL_MODELS.get(model_id)
    if not entry or entry["user_id"] != user["id"]:
        raise HTTPException(status_code=404, detail="Trained model session expired. Please train the dataset again.")

    raw_bytes = await file.read()
    buf = io.BytesIO(raw_bytes)
    buf.name = file.filename or "batch.csv"
    try:
        df_new = load_uploaded_file(buf, file_format)
        out_df = predict_universal_batch(entry["pipeline"], entry["feature_names"], df_new)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    churn_yes = int((out_df["Predicted_Churn"] == "Yes").sum())
    high_risk = int((out_df["Risk_Level"] == "High Risk").sum())
    avg_prob = round(float(out_df["Churn_Probability_%"].mean()), 2) if len(out_df) else 0.0

    record_user_prediction(
        user["id"],
        f"Custom Batch ({entry['source_name']})",
        f"{file.filename} ({len(out_df)} rows)",
        f"{churn_yes} Churned",
        avg_prob,
        f"{high_risk} High Risk",
    )

    return {
        "rows_processed": int(len(out_df)),
        "predicted_churn_count": churn_yes,
        "high_risk_count": high_risk,
        "preview": out_df.head(40).fillna("").to_dict(orient="records"),
        "csv_output": out_df.to_csv(index=False),
    }


# Serve frontend/ locally when running `python api.py`
if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)
