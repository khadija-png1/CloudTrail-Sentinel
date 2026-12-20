from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .heuristics import BaselineThresholds, predict_baseline_windows


def evaluate_baseline(
    X_split: pd.DataFrame,
    y_split: pd.Series,
    thresholds: BaselineThresholds = BaselineThresholds(),
) -> dict[str, float]:
    preds = predict_baseline_windows(X_split, thresholds=thresholds)
    y_pred = preds["rule_label"]

    y_true_bin = np.where(y_split.to_numpy() == "NORMAL", 0, 1)
    y_pred_bin = np.where(y_pred.to_numpy() == "NORMAL", 0, 1)

    vn, fp, fn, vp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    fpr = fp / (fp + vn) if (fp + vn) else 0.0

    return {
        "rule_macro_f1": float(f1_score(y_split, y_pred, average="macro", zero_division=0)),
        "rule_accuracy": float(accuracy_score(y_split, y_pred)),
        "rule_bin_precision_attack": float(
            precision_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
        ),
        "rule_bin_recall_attack": float(
            recall_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
        ),
        "rule_bin_f1_attack": float(
            f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
        ),
        "rule_bin_fpr": float(fpr),
        "rule_vp": float(vp),
        "rule_vn": float(vn),
        "rule_fp": float(fp),
        "rule_fn": float(fn),
    }


def save_baseline_comparison(
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    ml_metrics_path: str | Path = "artifacts/models/metrics.json",
    output_path: str | Path = "artifacts/models/baseline_comparison.json",
) -> dict[str, object]:
    ml_metrics = {}
    ml_path = Path(ml_metrics_path)
    if ml_path.exists():
        ml_metrics = json.loads(ml_path.read_text(encoding="utf-8"))

    payload: dict[str, object] = {
        "baseline_val": val_metrics,
        "baseline_test": test_metrics,
        "ml_summary": ml_metrics,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload