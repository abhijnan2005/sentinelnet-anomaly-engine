import json
import os
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import prepare_splits
from src.model import DeepAutoencoder, HybridAnomalyScorer


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    f1s = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-9)
    return float(thresholds[int(np.argmax(f1s))])


def train_and_evaluate(
    artifacts_dir: str = "artifacts",
    n_samples: int = 25000,
    epochs: int = 35,
    batch_size: int = 256,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(artifacts_dir, exist_ok=True)

    splits = prepare_splits(n_samples=n_samples, seed=seed)
    X_train_norm = splits["X_train_normal"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    scaler = splits["scaler"]

    # 1. Train PyTorch Deep Autoencoder strictly on normal transactions
    model = DeepAutoencoder(input_dim=X_train_norm.shape[1], latent_dim=8, dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_norm)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = None
    X_val_norm_t = torch.from_numpy(X_val[y_val == 0])

    for _ in range(epochs):
        model.train()
        for (batch_x,) in loader:
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_norm_t), X_val_norm_t).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # 2. Fit IsolationForest on normal training data
    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.015,
        random_state=seed,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_norm)

    # 3. Calibrate ensemble normalization statistics
    ae_train_err = model.reconstruction_error(torch.from_numpy(X_train_norm))
    if_train_err = -iso_forest.score_samples(X_train_norm)
    ae_mean, ae_std = float(np.mean(ae_train_err)), float(np.std(ae_train_err))
    if_mean, if_std = float(np.mean(if_train_err)), float(np.std(if_train_err))

    scorer = HybridAnomalyScorer(
        autoencoder=model,
        iso_forest=iso_forest,
        ae_mean=ae_mean,
        ae_std=ae_std,
        if_mean=if_mean,
        if_std=if_std,
        threshold=0.0,
        ae_weight=0.65,
    )

    # 4. Ablation study on validation-tuned thresholds -> held-out test set
    ae_val = model.reconstruction_error(torch.from_numpy(X_val))
    if_val = -iso_forest.score_samples(X_val)
    hyb_val = scorer.score_batch(X_val)

    ae_thr = _best_f1_threshold(y_val, ae_val)
    if_thr = _best_f1_threshold(y_val, if_val)
    scorer.threshold = _best_f1_threshold(y_val, hyb_val)

    ae_test = model.reconstruction_error(torch.from_numpy(X_test))
    if_test = -iso_forest.score_samples(X_test)
    test_preds, test_scores = scorer.predict(X_test)

    def summarize(scores, thr):
        preds = (scores >= thr).astype(np.int64)
        return {
            "roc_auc": round(float(roc_auc_score(y_test, scores)), 4),
            "pr_auc": round(float(average_precision_score(y_test, scores)), 4),
            "precision": round(float(precision_score(y_test, preds)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
            "f1_score": round(float(f1_score(y_test, preds)), 4),
        }

    ablation = {
        "isolation_forest_only": summarize(if_test, if_thr),
        "autoencoder_only": summarize(ae_test, ae_thr),
        "hybrid_ensemble": summarize(test_scores, scorer.threshold),
    }

    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

    # 5. Benchmark single-transaction CPU inference latency (PyTorch Autoencoder)
    latencies_ms = []
    sample_t = torch.from_numpy(X_test[:1])
    for _ in range(50):
        _ = model.reconstruction_error(sample_t)
    for i in range(1000):
        x1 = torch.from_numpy(X_test[i : i + 1])
        t0 = time.perf_counter()
        _ = model.reconstruction_error(x1)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
    latencies_ms.sort()

    hyb_m = ablation["hybrid_ensemble"]
    metrics = {
        "dataset_samples": n_samples,
        "test_samples": int(len(y_test)),
        "test_anomalies": int(np.sum(y_test)),
        **hyb_m,
        "ablation": ablation,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": round(scorer.threshold, 4),
        "ae_inference_p50_ms": round(float(latencies_ms[len(latencies_ms) // 2]), 3),
        "ae_inference_p99_ms": round(float(latencies_ms[int(len(latencies_ms) * 0.99)]), 3),
        "calibration": {
            "ae_mean": ae_mean,
            "ae_std": ae_std,
            "if_mean": if_mean,
            "if_std": if_std,
            "ae_weight": scorer.ae_weight,
            "threshold": scorer.threshold,
        },
    }

    torch.save(model.state_dict(), os.path.join(artifacts_dir, "autoencoder.pt"))
    with open(os.path.join(artifacts_dir, "scaler_and_if.pkl"), "wb") as f:
        pickle.dump({"scaler": scaler, "iso_forest": iso_forest}, f)
    with open(os.path.join(artifacts_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("=== SentinelNet Evaluation Report (Held-Out Test Set) ===")
    print(json.dumps({k: v for k, v in metrics.items() if k != "calibration"}, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
