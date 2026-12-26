import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple

FEATURE_NAMES = [
    "log_amount",
    "amount_zscore_user",
    "tx_velocity_1h",
    "tx_velocity_24h",
    "distance_from_home_km",
    "merchant_risk_score",
    "time_sin",
    "time_cos",
    "card_present",
    "intl_tx",
] + [f"latent_v{i}" for i in range(1, 21)]  # 30 total engineered features


def generate_transaction_dataset(
    n_samples: int = 25000,
    anomaly_ratio: float = 0.015,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a deterministic 30-feature tabular transaction dataset with
    realistic class imbalance (~1.5% fraud), heavy-tailed normal outliers
    (e.g., travel purchases), and subtle off-manifold fraud sub-populations.
    """
    rng = np.random.default_rng(seed)
    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies

    # Low-rank latent behavioral structure for legitimate transactions
    latent_dim = 8
    proj = rng.normal(0.0, 0.75, size=(latent_dim, 30))
    z_norm = rng.normal(0.0, 1.0, size=(n_normal, latent_dim))
    X_norm = z_norm @ proj + rng.normal(0.0, 0.55, size=(n_normal, 30))

    # Realistic normal feature distributions (including legitimate travel/high-spend tails)
    X_norm[:, 0] = rng.normal(3.6, 0.95, size=n_normal)             # log_amount
    X_norm[:, 1] = rng.normal(0.0, 1.05, size=n_normal)             # amount_zscore_user
    X_norm[:, 2] = rng.poisson(1.3, size=n_normal).astype(float)    # tx_velocity_1h
    X_norm[:, 3] = rng.poisson(4.5, size=n_normal).astype(float)    # tx_velocity_24h
    X_norm[:, 4] = rng.exponential(28.0, size=n_normal)             # distance_from_home_km
    X_norm[:, 5] = rng.beta(1.8, 7.5, size=n_normal)                # merchant_risk_score
    hours = rng.uniform(0, 24, size=n_normal)
    X_norm[:, 6] = np.sin(2 * np.pi * hours / 24.0)
    X_norm[:, 7] = np.cos(2 * np.pi * hours / 24.0)
    X_norm[:, 8] = rng.binomial(1, 0.70, size=n_normal).astype(float)
    X_norm[:, 9] = rng.binomial(1, 0.10, size=n_normal).astype(float)

    # Inject 1% legitimate "travel/big-ticket" normal outliers to challenge false-positive rate
    n_legit_outliers = int(n_normal * 0.01)
    X_norm[:n_legit_outliers, 0] += rng.uniform(1.2, 2.2, size=n_legit_outliers)
    X_norm[:n_legit_outliers, 4] += rng.uniform(120.0, 350.0, size=n_legit_outliers)
    X_norm[:n_legit_outliers, 9] = 1.0

    # Multi-modal fraud: overlapping distributions + subtle off-manifold latent shifts
    z_anom = rng.normal(0.0, 1.25, size=(n_anomalies, latent_dim))
    X_anom = z_anom @ proj + rng.normal(0.0, 1.05, size=(n_anomalies, 30))

    m1 = n_anomalies // 3
    m2 = (2 * n_anomalies) // 3
    X_anom[:, 0] = rng.normal(5.0, 1.15, size=n_anomalies)
    X_anom[:, 1] = rng.normal(2.1, 1.25, size=n_anomalies)
    X_anom[:m1, 2] = rng.poisson(5.2, size=m1).astype(float)
    X_anom[m1:m2, 4] = rng.exponential(180.0, size=m2 - m1)
    X_anom[m2:, 10:18] += rng.normal(1.65, 0.85, size=(n_anomalies - m2, 8))
    X_anom[:, 5] = rng.beta(3.8, 3.5, size=n_anomalies)
    hours_a = rng.uniform(0, 9, size=n_anomalies)
    X_anom[:, 6] = np.sin(2 * np.pi * hours_a / 24.0)
    X_anom[:, 7] = np.cos(2 * np.pi * hours_a / 24.0)
    X_anom[:, 8] = rng.binomial(1, 0.30, size=n_anomalies).astype(float)
    X_anom[:, 9] = rng.binomial(1, 0.45, size=n_anomalies).astype(float)

    X = np.vstack([X_norm, X_anom]).astype(np.float32)
    y = np.concatenate([np.zeros(n_normal, dtype=np.int64), np.ones(n_anomalies, dtype=np.int64)])

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def prepare_splits(
    n_samples: int = 25000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Creates stratified train/val/test splits (60%/20%/20%) and fits StandardScaler
    strictly on normal training transactions to prevent data leakage.
    """
    X, y = generate_transaction_dataset(n_samples=n_samples, seed=seed)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    X_train_normal = X_train[y_train == 0]
    scaler = StandardScaler()
    X_train_norm_scaled = scaler.fit_transform(X_train_normal).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    return {
        "X_train_normal": X_train_norm_scaled,
        "X_val": X_val_scaled,
        "y_val": y_val,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
    }
