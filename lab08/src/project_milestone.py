from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_adult():
    # OpenML Adult (adult v2), same project dataset used for the Lab 4 pipeline.
    from sklearn.datasets import fetch_openml
    bunch = fetch_openml("adult", version=2, as_frame=True)
    frame = bunch.frame.copy()
    target_name = bunch.target.name if hasattr(bunch.target, "name") else "class"
    if target_name not in frame.columns:
        target_name = "class" if "class" in frame.columns else frame.columns[-1]
    y = frame.pop(target_name)
    return frame, y


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    # OpenML Adult uses these canonical column names.
    normalized = {str(c).strip().lower().replace("_", "-"): c for c in x.columns}
    gain = normalized.get("capital-gain")
    loss = normalized.get("capital-loss")
    hours = normalized.get("hours-per-week")
    age = normalized.get("age")
    if gain and loss:
        x["capital_net"] = (
            pd.to_numeric(x[gain], errors="coerce")
            - pd.to_numeric(x[loss], errors="coerce")
        )
    if hours and age:
        x["hours_per_age"] = (
            pd.to_numeric(x[hours], errors="coerce")
            / (pd.to_numeric(x[age], errors="coerce") + 1.0)
        )
    return x


def normalize_target(y: pd.Series) -> np.ndarray:
    values = y.astype(str).str.strip().str.replace(".", "", regex=False)
    positive = values.isin({">50K", "1", "True", "true"})
    return positive.astype(int).to_numpy()


def run_project_milestone(cfg: dict, root: Path) -> dict:
    x, y_raw = load_adult()
    x = engineer_features(x)
    y = normalize_target(y_raw)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=float(cfg["project_milestone"]["test_size"]),
        random_state=int(cfg["project_milestone"]["random_state"]),
        stratify=y,
    )

    numeric = x_train.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in x_train.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])
    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, solver="lbfgs")),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {
        "project": "Adult Income classification (Lab 4 pipeline milestone)",
        "dataset": "OpenML adult v2",
        "rows": int(len(x)),
        "features_after_engineering": int(x.shape[1]),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "split": "stratified 70/30; preprocessing fitted on training split only",
        "model": "LogisticRegression(max_iter=2000)",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "feature_engineering": ["capital_net", "hours_per_age"],
        "note": "Metrics are freshly computed; they may differ from Lab 4 due to split and pipeline details.",
    }

    model_path = root / cfg["project_milestone"]["model_output"]
    metrics_path = root / cfg["project_milestone"]["metrics_output"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
