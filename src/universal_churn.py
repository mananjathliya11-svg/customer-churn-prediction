# src/universal_churn.py
# Purpose: Universal Auto-ML Churn Trainer & Predictor for any company dataset
# Supports CSV, TSV, semicolon-delimited, and JSON files without extra libraries.

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_uploaded_file(uploaded_file, file_format="Auto-detect"):
    """
    Read an uploaded file in CSV, TSV, semicolon-CSV, or JSON format.
    Returns a pandas DataFrame.
    """
    name = uploaded_file.name.lower()

    if file_format == "JSON (.json)" or (file_format == "Auto-detect" and name.endswith(".json")):
        uploaded_file.seek(0)
        return pd.read_json(uploaded_file)

    if file_format == "TSV (Tab-separated)" or (file_format == "Auto-detect" and name.endswith(".tsv")):
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep="\t")

    if file_format == "Semicolon CSV (;)":
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=";")

    # Auto-detect delimiter for .csv / .txt
    uploaded_file.seek(0)
    try:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
    except Exception:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
    return df


def detect_id_columns(df, target_col=None):
    """
    Guess likely ID/name columns that shouldn't be used as ML features
    (e.g., customerID, user_id, email, or unique text identifiers).
    """
    id_cols = []
    n_rows = len(df)
    for col in df.columns:
        if col == target_col:
            continue
        low = col.lower()
        if any(tok in low for tok in ["customerid", "user_id", "userid", "_id", "email", "phone"]):
            id_cols.append(col)
        elif low == "id":
            id_cols.append(col)
        elif not pd.api.types.is_numeric_dtype(df[col]) and n_rows > 20:
            if df[col].nunique(dropna=True) / n_rows > 0.95:
                id_cols.append(col)
    return id_cols


def _clean_numeric_strings(df, exclude_cols):
    """Convert text columns that actually hold numbers (e.g. '29.85' or blanks) to float."""
    df = df.copy()
    for col in df.columns:
        if col in exclude_cols or pd.api.types.is_numeric_dtype(df[col]):
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        non_null_orig = df[col].dropna()
        if len(non_null_orig) > 0 and converted.notna().sum() / len(non_null_orig) >= 0.85:
            df[col] = converted
    return df


def _build_feature_schema(X):
    """Extract column types and ranges/options so the UI can auto-generate a prediction form."""
    schema = []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            col_min = float(X[col].min()) if X[col].notna().any() else 0.0
            col_max = float(X[col].max()) if X[col].notna().any() else 100.0
            col_med = float(X[col].median()) if X[col].notna().any() else 0.0
            is_int = pd.api.types.is_integer_dtype(X[col])
            schema.append({
                "name": col,
                "type": "numeric",
                "is_int": is_int,
                "min": col_min,
                "max": col_max if col_max > col_min else col_min + 1.0,
                "default": col_med,
            })
        else:
            options = [str(v) for v in X[col].dropna().unique().tolist()][:50]
            if not options:
                options = ["Unknown"]
            schema.append({
                "name": col,
                "type": "categorical",
                "options": options,
                "default": options[0],
            })
    return schema


def train_universal_models(df, target_col, positive_label, drop_cols=None):
    """
    Auto-preprocess any uploaded dataset, train Logistic Regression, Decision Tree,
    and Random Forest, pick the best model by F1-Score, and return everything needed
    for evaluation and live predictions.
    """
    drop_cols = drop_cols or []
    work_df = df.dropna(subset=[target_col]).copy()

    # Build binary target (1 = churned, 0 = stayed)
    y = (work_df[target_col].astype(str) == str(positive_label)).astype(int)
    if y.nunique() < 2:
        raise ValueError(
            f"Target column '{target_col}' must have both churned and non-churned examples."
        )

    cols_to_drop = [c for c in ([target_col] + list(drop_cols)) if c in work_df.columns]
    X = work_df.drop(columns=cols_to_drop)
    if X.shape[1] == 0:
        raise ValueError("No feature columns left to train on. Uncheck some dropped columns.")

    X = _clean_numeric_strings(X, exclude_cols=[])

    # Separate numeric and categorical columns
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    # Ensure categorical columns are clean strings
    for c in cat_cols:
        X[c] = X[c].astype(str)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    stratify_arg = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    trained_pipelines = {}
    rows = []
    cms = {}

    for name, clf in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
            "F1-Score": round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        })
        cms[name] = confusion_matrix(y_test, y_pred)
        trained_pipelines[name] = pipe

    results_df = pd.DataFrame(rows)
    best_row = results_df.loc[results_df["F1-Score"].idxmax()]
    best_name = best_row["Model"]
    best_pipeline = trained_pipelines[best_name]

    # Compute grouped feature importance using the Random Forest pipeline
    rf_pipe = trained_pipelines["Random Forest"]
    importance_df = _extract_grouped_importance(rf_pipe, num_cols, cat_cols)

    return {
        "best_pipeline": best_pipeline,
        "best_name": best_name,
        "results_df": results_df,
        "cms": cms,
        "feature_names": list(X.columns),
        "feature_schema": _build_feature_schema(X),
        "importance_df": importance_df,
        "train_count": len(X_train),
        "test_count": len(X_test),
        "churn_rate": round(float(y.mean()) * 100, 2),
    }


def _extract_grouped_importance(rf_pipe, num_cols, cat_cols):
    """Aggregate one-hot encoded importances back to original column names."""
    clf = rf_pipe.named_steps["clf"]
    prep = rf_pipe.named_steps["prep"]
    importances = clf.feature_importances_

    grouped = {}
    idx = 0
    for col in num_cols:
        grouped[col] = float(importances[idx])
        idx += 1

    if cat_cols:
        ohe = prep.named_transformers_["cat"].named_steps["encoder"]
        for col, cats in zip(cat_cols, ohe.categories_):
            span = len(cats)
            grouped[col] = float(np.sum(importances[idx : idx + span]))
            idx += span

    imp_df = pd.DataFrame(
        [{"Feature": k, "Importance": round(v, 4)} for k, v in grouped.items()]
    ).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    return imp_df


def predict_universal_single(pipeline, feature_names, customer_dict):
    """Predict churn + probability for one custom customer dictionary."""
    df_one = pd.DataFrame([customer_dict])[feature_names]
    pred = int(pipeline.predict(df_one)[0])
    prob = float(pipeline.predict_proba(df_one)[0][1])
    risk = "High Risk" if prob >= 0.70 else ("Medium Risk" if prob >= 0.40 else "Low Risk")
    return {
        "churn": "Yes" if pred == 1 else "No",
        "probability": round(prob * 100, 2),
        "risk_level": risk,
    }


def predict_universal_batch(pipeline, feature_names, df_new):
    """Predict churn + probability for an entire uploaded unlabelled file."""
    missing = [c for c in feature_names if c not in df_new.columns]
    if missing:
        raise ValueError(f"Uploaded file is missing columns used during training: {missing}")

    X_new = df_new[feature_names].copy()
    preds = pipeline.predict(X_new)
    probs = pipeline.predict_proba(X_new)[:, 1]

    out = df_new.copy()
    out["Predicted_Churn"] = ["Yes" if int(p) == 1 else "No" for p in preds]
    out["Churn_Probability_%"] = [round(float(pr) * 100, 2) for pr in probs]
    out["Risk_Level"] = [
        "High Risk" if pr >= 0.70 else ("Medium Risk" if pr >= 0.40 else "Low Risk")
        for pr in probs
    ]
    return out


def generate_spotify_demo_df(n_rows=600, seed=42):
    """
    Create a realistic sample Music Streaming (Spotify-like) subscriber dataset
    so visitors can test Universal Mode immediately with 1 click.
    """
    rng = np.random.default_rng(seed)

    plans = rng.choice(["Free-Trial", "Individual", "Duo", "Family", "Student"], size=n_rows, p=[0.20, 0.40, 0.15, 0.15, 0.10])
    plan_fee = {"Free-Trial": 0.0, "Student": 5.99, "Individual": 10.99, "Duo": 14.99, "Family": 16.99}
    monthly_fee = np.array([plan_fee[p] for p in plans])

    tenure_months = rng.integers(1, 48, size=n_rows)
    listening_hours = np.round(rng.gamma(shape=3.0, scale=4.5, size=n_rows), 1)
    skips_per_day = rng.integers(0, 25, size=n_rows)
    playlists_created = rng.integers(0, 30, size=n_rows)
    days_since_login = rng.integers(0, 45, size=n_rows)
    support_tickets = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.65, 0.22, 0.09, 0.04])
    device_type = rng.choice(["Mobile", "Desktop", "Smart Speaker", "Web"], size=n_rows, p=[0.55, 0.25, 0.10, 0.10])
    offline_downloads = rng.choice(["Yes", "No"], size=n_rows, p=[0.60, 0.40])

    # Realistic churn probability formula
    logit = (
        -1.2
        + 0.07 * days_since_login
        + 0.06 * skips_per_day
        + 0.55 * support_tickets
        - 0.04 * tenure_months
        - 0.06 * listening_hours
        - 0.04 * playlists_created
        + np.where(plans == "Free-Trial", 1.1, 0.0)
        + np.where(offline_downloads == "No", 0.5, -0.3)
    )
    prob = 1 / (1 + np.exp(-logit))
    churned = np.where(rng.random(n_rows) < prob, "Yes", "No")

    return pd.DataFrame({
        "subscriber_id": [f"SP-{1000 + i}" for i in range(n_rows)],
        "subscription_plan": plans,
        "monthly_fee": monthly_fee,
        "tenure_months": tenure_months,
        "listening_hours_per_week": listening_hours,
        "skips_per_day": skips_per_day,
        "playlists_created": playlists_created,
        "days_since_last_login": days_since_login,
        "support_tickets": support_tickets,
        "device_type": device_type,
        "offline_downloads": offline_downloads,
        "churned": churned,
    })
