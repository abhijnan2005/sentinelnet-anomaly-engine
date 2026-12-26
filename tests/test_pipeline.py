import os
import tempfile
import unittest
import numpy as np
import torch

from src.alert_store import AlertStore
from src.dataset import generate_transaction_dataset, prepare_splits
from src.model import DeepAutoencoder
from src.train import train_and_evaluate


class TestSentinelNet(unittest.TestCase):
    def test_dataset_shapes_and_imbalance(self):
        X, y = generate_transaction_dataset(n_samples=2000, anomaly_ratio=0.02, seed=7)
        self.assertEqual(X.shape, (2000, 30))
        self.assertEqual(int(y.sum()), 40)

    def test_autoencoder_forward_and_mse(self):
        ae = DeepAutoencoder(input_dim=30, latent_dim=8)
        x = torch.randn(16, 30)
        out = ae(x)
        self.assertEqual(out.shape, (16, 30))
        err = ae.reconstruction_error(x)
        self.assertEqual(err.shape, (16,))
        self.assertTrue(np.all(err >= 0))

    def test_end_to_end_training_quality(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = train_and_evaluate(artifacts_dir=tmpdir, n_samples=5000, epochs=10, seed=42)
            self.assertGreater(metrics["roc_auc"], 0.95)
            self.assertGreater(metrics["f1_score"], 0.70)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "autoencoder.pt")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "metrics.json")))

    def test_alert_store_persistence(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            db_path = tf.name
        try:
            store = AlertStore(db_path)
            store.log_alert("tx_001", 4.82, 2.50, 0.41, [0.1] * 30)
            alerts = store.recent_alerts(5)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["transaction_id"], "tx_001")
            store.close()
        finally:
            os.remove(db_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
