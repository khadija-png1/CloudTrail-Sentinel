from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SentinelPredictor:
    iso_forest: object
    rf_classifier: object
    feature_columns: list[str]

    @classmethod
    def from_artifacts(cls, artifacts_dir: str | Path = "artifacts/models") -> SentinelPredictor:
        base = Path(artifacts_dir)
        columns_path = base / "feature_columns.json"
        if not columns_path.exists():
            raise FileNotFoundError(f"Contrat de features introuvable : {columns_path}")

        feature_columns = json.loads(columns_path.read_text(encoding="utf-8"))
        iso_forest = joblib.load(base / "isolation_forest.joblib")
        rf_classifier = joblib.load(base / "random_forest.joblib")

        return cls(
            iso_forest=iso_forest,
            rf_classifier=rf_classifier,
            feature_columns=list(feature_columns),
        )

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [col for col in self.feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes pour l'inference : {missing}")
        aligned = df[self.feature_columns].copy()
        return aligned.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    def predict_windows(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Retourne les predictions RF + score/flag d'anomalie Isolation Forest."""
        if features_df.empty:
            return pd.DataFrame(
                columns=[
                    "identity",
                    "window_start",
                    "rf_label",
                    "rf_confidence",
                    "iso_score",
                    "is_anomaly_iso",
                ]
            )

        X = self._align_features(features_df)

        rf_pred = self.rf_classifier.predict(X)
        rf_proba = self.rf_classifier.predict_proba(X)
        rf_conf = np.max(rf_proba, axis=1)

        # decision_function : plus c'est bas/negatif, plus la fenetre est isolee
        iso_scores = self.iso_forest.decision_function(X)
        iso_raw_pred = self.iso_forest.predict(X)  # -1 = anomalie, 1 = normal

        out = pd.DataFrame(
            {
                "rf_label": rf_pred,
                "rf_confidence": np.round(rf_conf, 4),
                "iso_score": np.round(iso_scores, 4),
                "is_anomaly_iso": iso_raw_pred == -1,
            },
            index=features_df.index,
        )

        for key in ("identity", "window_start"):
            if key in features_df.columns:
                out.insert(0, key, features_df[key].values)

        return out