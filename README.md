# SentinelNet — Real-Time Anomaly Detection & Inference Engine

SentinelNet is an end-to-end semi-supervised machine learning and real-time inference system built with **PyTorch, Scikit-learn, FastAPI, SQLite, and Docker**. It detects rare financial transaction anomalies (~1.5% class imbalance) using a calibrated **Deep Symmetric Autoencoder + Isolation Forest** hybrid ensemble and serves sub-millisecond predictions via REST API.

## System Overview

```
Raw Transaction (30 Features)
        │
        ▼
  StandardScaler (fit strictly on normal train split — zero leakage)
        │
   ┌────┴──────────────────────┐
   ▼                           ▼
PyTorch DeepAutoencoder   IsolationForest
(30 → 64 → 24 → 8 → 30)   (150 Trees)
Reconstruction MSE        Path-Length Score
   └────┬──────────────────────┘
        ▼
Calibrated Z-Score Fusion (w_ae=0.65, w_if=0.35)
        │
        ▼
Validation-Tuned F1 Threshold ──► FastAPI /predict & SQLite Alert Store
```

### Key Engineering Highlights
- **Leak-Free Semi-Supervised Pipeline:** Trains the PyTorch `DeepAutoencoder` (`BatchNorm1d`, `LeakyReLU`, `Dropout`, `AdamW`, `CosineAnnealingLR`) and `StandardScaler` exclusively on legitimate transactions, learning the underlying normal behavioral manifold.
- **Calibrated Hybrid Scoring:** Fuses standardized autoencoder reconstruction error with `IsolationForest` anomaly scores and automatically optimizes the decision threshold on a stratified validation split to maximize F1-score.
- **Low-Latency Serving & Auditability:** FastAPI service supports single (`/predict`) and vectorized batch (`/predict/batch`) scoring, persisting flagged anomalies into an indexed SQLite `anomaly_alerts` table (`/alerts/recent`).

## Quick Start

```bash
pip install -r requirements.txt

# Train model, run ablation study, benchmark latency, and save artifacts/
python -m src.train

# Run unit tests
python -m unittest discover -s tests -v

# Start real-time inference API
uvicorn src.inference_api:app --host 0.0.0.0 --port 8001
```

### Docker
```bash
docker build -t sentinelnet .
docker run -p 8001:8001 sentinelnet
```

## Held-Out Test Set Ablation Results (25,000 Transactions, 1.5% Anomaly Rate)

| Model Variant | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Isolation Forest Only | 0.9742 | 0.5962 | 0.5479 | 0.5333 | 0.5405 |
| PyTorch Deep Autoencoder Only | 0.9962 | 0.9444 | 0.9265 | 0.8400 | 0.8811 |
| **Hybrid Ensemble (AE + IF)** | **0.9982** | **0.9541** | 0.8553 | **0.8667** | 0.8609 |

- **PyTorch Autoencoder CPU Inference Latency (1,000 single-tx runs):** `0.66 ms` p50 | `1.25 ms` p99.
