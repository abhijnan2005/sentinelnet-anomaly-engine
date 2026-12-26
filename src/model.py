import numpy as np
import torch
import torch.nn as nn


class DeepAutoencoder(nn.Module):
    """
    Symmetric bottleneck autoencoder trained exclusively on normal transactions.
    Anomalous transactions deviate from the learned low-dimensional manifold,
    resulting in significantly elevated per-sample reconstruction MSE.
    """

    def __init__(self, input_dim: int = 30, latent_dim: int = 8, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(64, 24),
            nn.BatchNorm1d(24),
            nn.LeakyReLU(0.1),
            nn.Linear(24, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 24),
            nn.BatchNorm1d(24),
            nn.LeakyReLU(0.1),
            nn.Linear(24, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    @torch.no_grad()
    def reconstruction_error(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        recon = self.forward(x)
        mse = torch.mean((x - recon) ** 2, dim=1)
        return mse.cpu().numpy()


class HybridAnomalyScorer:
    """
    Combines normalized DeepAutoencoder reconstruction MSE with IsolationForest
    anomaly scores using calibrated z-score fusion for stronger precision-recall.
    """

    def __init__(
        self,
        autoencoder: DeepAutoencoder,
        iso_forest,
        ae_mean: float,
        ae_std: float,
        if_mean: float,
        if_std: float,
        threshold: float,
        ae_weight: float = 0.65,
    ):
        self.autoencoder = autoencoder
        self.iso_forest = iso_forest
        self.ae_mean = ae_mean
        self.ae_std = max(ae_std, 1e-6)
        self.if_mean = if_mean
        self.if_std = max(if_std, 1e-6)
        self.threshold = threshold
        self.ae_weight = ae_weight

    def score_batch(self, x_scaled: np.ndarray) -> np.ndarray:
        tensor_x = torch.from_numpy(x_scaled.astype(np.float32))
        ae_raw = self.autoencoder.reconstruction_error(tensor_x)
        # Higher IsolationForest score_samples = more normal -> negate so higher = more anomalous
        if_raw = -self.iso_forest.score_samples(x_scaled)

        ae_z = (ae_raw - self.ae_mean) / self.ae_std
        if_z = (if_raw - self.if_mean) / self.if_std
        return (self.ae_weight * ae_z) + ((1.0 - self.ae_weight) * if_z)

    def predict(self, x_scaled: np.ndarray):
        scores = self.score_batch(x_scaled)
        preds = (scores >= self.threshold).astype(np.int64)
        return preds, scores
