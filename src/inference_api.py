import json
import os
import pickle
import time
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.alert_store import AlertStore
from src.model import DeepAutoencoder, HybridAnomalyScorer

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
ALERTS_DB = os.getenv("ALERTS_DB_PATH", "sentinel_alerts.db")

app = FastAPI(title="SentinelNet Real-Time Anomaly Inference API")
alert_store = AlertStore(ALERTS_DB)


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., examples=["tx_98421"])
    features: List[float] = Field(..., min_length=30, max_length=30)


class BatchTransactionRequest(BaseModel):
    transactions: List[TransactionRequest]


def load_artifacts():
    metrics_path = os.path.join(ARTIFACTS_DIR, "metrics.json")
    model_path = os.path.join(ARTIFACTS_DIR, "autoencoder.pt")
    pkl_path = os.path.join(ARTIFACTS_DIR, "scaler_and_if.pkl")

    if not (os.path.exists(metrics_path) and os.path.exists(model_path) and os.path.exists(pkl_path)):
        raise RuntimeError("Model artifacts missing. Run `python -m src.train` first.")

    with open(metrics_path) as f:
        metrics = json.load(f)
    with open(pkl_path, "rb") as f:
        bundle = pickle.load(f)

    ae = DeepAutoencoder(input_dim=30, latent_dim=8)
    ae.load_state_dict(torch.load(model_path, map_location="cpu"))
    ae.eval()

    cal = metrics["calibration"]
    scorer = HybridAnomalyScorer(
        autoencoder=ae,
        iso_forest=bundle["iso_forest"],
        ae_mean=cal["ae_mean"],
        ae_std=cal["ae_std"],
        if_mean=cal["if_mean"],
        if_std=cal["if_std"],
        threshold=cal["threshold"],
        ae_weight=cal["ae_weight"],
    )
    return bundle["scaler"], scorer, metrics


scaler, scorer, model_metrics = load_artifacts()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "threshold": scorer.threshold}


@app.get("/model/metrics")
def get_metrics():
    return {k: v for k, v in model_metrics.items() if k != "calibration"}


@app.post("/predict")
def predict_single(req: TransactionRequest):
    t0 = time.perf_counter()
    x = np.array([req.features], dtype=np.float32)
    x_scaled = scaler.transform(x).astype(np.float32)
    preds, scores = scorer.predict(x_scaled)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    is_anomaly = bool(preds[0] == 1)
    score = float(scores[0])
    if is_anomaly:
        alert_store.log_alert(req.transaction_id, score, scorer.threshold, latency_ms, req.features)

    return {
        "transaction_id": req.transaction_id,
        "is_anomaly": is_anomaly,
        "anomaly_score": round(score, 4),
        "threshold": round(scorer.threshold, 4),
        "latency_ms": round(latency_ms, 3),
    }


@app.post("/predict/batch")
def predict_batch(req: BatchTransactionRequest):
    if not req.transactions:
        raise HTTPException(status_code=400, detail="Empty transaction batch")
    t0 = time.perf_counter()
    X = np.array([t.features for t in req.transactions], dtype=np.float32)
    X_scaled = scaler.transform(X).astype(np.float32)
    preds, scores = scorer.predict(X_scaled)
    total_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    for tx, p, s in zip(req.transactions, preds, scores):
        flagged = bool(p == 1)
        if flagged:
            alert_store.log_alert(tx.transaction_id, float(s), scorer.threshold, total_ms, tx.features)
        results.append(
            {
                "transaction_id": tx.transaction_id,
                "is_anomaly": flagged,
                "anomaly_score": round(float(s), 4),
            }
        )
    return {"count": len(results), "batch_latency_ms": round(total_ms, 3), "results": results}


@app.get("/alerts/recent")
def recent_alerts(limit: int = 20):
    return {"alerts": alert_store.recent_alerts(limit=limit)}
