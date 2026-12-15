from io import BytesIO
from uuid import uuid4
from threading import Lock
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, HTTPException
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

app = FastAPI(title="DataMind AI", version="0.1.0")
datasets, models = {}, {}
lock = Lock()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/datasets")
async def upload(file: UploadFile):
    raw = await file.read(10_000_001)
    if len(raw) > 10_000_000:
        raise HTTPException(413, "Maximum upload is 10 MB")
    try:
        name = (file.filename or "").lower()
        if name.endswith(".csv"):
            df = pd.read_csv(BytesIO(raw))
        elif name.endswith(".xlsx"):
            df = pd.read_excel(BytesIO(raw))
        else:
            raise ValueError("Use CSV or XLSX")
        if df.empty or df.shape[1] > 100 or len(df) > 50000:
            raise ValueError("Dataset must contain 1–50000 rows and at most 100 columns")
        df.columns = df.columns.astype(str)
        if not df.columns.is_unique:
            raise ValueError("Duplicate column names")
        df = df.replace([np.inf, -np.inf], np.nan)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    key = uuid4().hex
    with lock:
        if len(datasets) >= 20:
            raise HTTPException(503, "Dataset capacity reached")
        datasets[key] = df
    return {"id": key, "rows": len(df), "columns": list(df.columns),
            "types": df.dtypes.astype(str).to_dict(),
            "missing": df.isna().sum().to_dict(),
            "duplicates": int(df.duplicated().sum()),
            "preview": df.head(10).astype(object).where(pd.notna(df.head(10)), None).to_dict("records")}

class TrainRequest(BaseModel):
    dataset_id: str
    target: str
    task: str = "auto"

@app.post("/train")
def train(req: TrainRequest):
    df = datasets.get(req.dataset_id)
    if df is None or req.target not in df:
        raise HTTPException(404, "Dataset or target not found")
    df = df.drop_duplicates().dropna(subset=[req.target])
    y = df[req.target]
    X = df.drop(columns=[req.target])
    if len(df) < 30 or X.empty or y.nunique() < 2:
        raise HTTPException(400, "Need at least 30 unique labeled rows, features and varying targets")
    task = req.task
    if task == "auto":
        task = "regression" if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20 else "classification"
    if task not in ("classification", "regression"):
        raise HTTPException(400, "Invalid task")
    cls = task == "classification"
    if cls:
        y = y.astype(str)
        if y.value_counts().min() < 5:
            raise HTTPException(400, "Each class needs at least five examples")
    elif not pd.api.types.is_numeric_dtype(y):
        raise HTTPException(400, "Regression requires numeric target")
    numeric = list(X.select_dtypes(include="number").columns)
    categorical = [c for c in X if c not in numeric]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)])
    candidates = {"logistic": LogisticRegression(max_iter=1000), "random_forest": RandomForestClassifier(n_estimators=80, random_state=42)} if cls else {"ridge": Ridge(), "random_forest": RandomForestRegressor(n_estimators=80, random_state=42)}
    try:
        xt, xv, yt, yv = train_test_split(X, y, test_size=.25, random_state=42, stratify=y if cls else None)
        cv = StratifiedKFold(3, shuffle=True, random_state=42) if cls else KFold(3, shuffle=True, random_state=42)
        scores, fitted = {}, {}
        for name, estimator in candidates.items():
            pipe = Pipeline([("preprocess", prep), ("model", estimator)])
            scores[name] = float(cross_val_score(pipe, xt, yt, cv=cv, scoring="f1_weighted" if cls else "neg_mean_absolute_error", error_score="raise").mean())
            fitted[name] = pipe
        best = max(scores, key=scores.get)
        pipe = fitted[best].fit(xt, yt)
        pred = pipe.predict(xv)
        metrics = {"accuracy": accuracy_score(yv, pred), "f1_weighted": f1_score(yv, pred, average="weighted")} if cls else {"mae": mean_absolute_error(yv, pred), "rmse": float(np.sqrt(mean_squared_error(yv, pred))), "r2": r2_score(yv, pred)}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    key = uuid4().hex
    with lock:
        if len(models) >= 20:
            raise HTTPException(503, "Model capacity reached")
        models[key] = (pipe, list(X.columns))
    return {"model_id": key, "task": task, "best_model": best, "cv_scores": scores, "test_metrics": metrics, "test_rows": len(xv), "features": list(X.columns)}

class PredictRequest(BaseModel):
    model_id: str
    rows: list[dict]

@app.post("/predict")
def predict(req: PredictRequest):
    if req.model_id not in models:
        raise HTTPException(404, "Model not found")
    if not 1 <= len(req.rows) <= 1000:
        raise HTTPException(400, "Provide 1–1000 rows")
    pipe, columns = models[req.model_id]
    if any(set(row) != set(columns) for row in req.rows):
        raise HTTPException(400, "Prediction fields must match training features")
    try:
        X = pd.DataFrame(req.rows, columns=columns)
        result = {"predictions": pipe.predict(X).tolist()}
        if hasattr(pipe, "predict_proba"):
            result.update(probabilities=pipe.predict_proba(X).tolist(), classes=pipe.classes_.tolist())
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc))
