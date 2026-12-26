import json
import sqlite3
import time
from typing import Any, Dict, List


class AlertStore:
    """SQLite persistence layer for flagged transaction anomalies."""

    def __init__(self, db_path: str = "sentinel_alerts.db"):
        self.db_path = db_path
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS anomaly_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                transaction_id TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                threshold REAL NOT NULL,
                latency_ms REAL NOT NULL,
                features_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_alerts_created ON anomaly_alerts(created_at DESC)"
        )
        self._conn.commit()

    def log_alert(
        self,
        transaction_id: str,
        anomaly_score: float,
        threshold: float,
        latency_ms: float,
        features: List[float],
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO anomaly_alerts
                (created_at, transaction_id, anomaly_score, threshold, latency_ms, features_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (time.time(), transaction_id, anomaly_score, threshold, latency_ms, json.dumps(features)),
        )
        self._conn.commit()

    def recent_alerts(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT id, created_at, transaction_id, anomaly_score, threshold, latency_ms
            FROM anomaly_alerts
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
