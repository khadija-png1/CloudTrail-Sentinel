from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from ..config import FEATURE_COLUMNS
from ..features import build_feature_windows, validate_logs

CLASS_LABELS = ["NORMAL", "S1-A", "S1-B", "S1-C"]


def _load_jsonl_logs(corpus_path: Path) -> list[dict]:
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus JSONL introuvable : {path}")
    logs: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            logs.append(json.loads(stripped))
    return logs


def load_dataset(corpus_path: Path, labels_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    logs = _load_jsonl_logs(Path(corpus_path))
    valid_logs = validate_logs(logs)
    features_df = build_feature_windows(valid_logs)
    labels_df = pd.read_csv(labels_path)

    features_df["window_start"] = pd.to_datetime(features_df["window_start"], utc=True)
    labels_df["window_start"] = pd.to_datetime(labels_df["window_start"], utc=True)

    merged = features_df.merge(
        labels_df,
        on=["identity", "window_start"],
        how="inner",
    ).sort_values(["window_start", "identity"])

    X = merged[list(FEATURE_COLUMNS)].copy()
    y = merged["label"].copy()
    return X, y


def split_dataset(
    X: pd.DataFrame, y: pd.Series, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _eval_isolation_forest_binary(
    iso: IsolationForest,
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
) -> dict[str, float]:
    y_true_bin = np.where(y == "NORMAL", 0, 1)
    raw_pred = iso.predict(X)
    y_pred_bin = np.where(raw_pred == -1, 1, 0)

    vn, fp, fn, vp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    fpr = fp / (fp + vn) if (fp + vn) else 0.0

    # Score positif plus eleve = plus susceptible d'etre une attaque
    anomaly_scores = -iso.decision_function(X)
    pr_auc = (
        float(average_precision_score(y_true_bin, anomaly_scores))
        if len(np.unique(y_true_bin)) > 1
        else 0.0
    )

    return {
        f"{split_name}_iso_accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
        f"{split_name}_iso_precision_attack": float(
            precision_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
        ),
        f"{split_name}_iso_recall_attack": float(
            recall_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
        ),
        f"{split_name}_iso_f1_attack": float(
            f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
        ),
        f"{split_name}_iso_fpr": float(fpr),
        f"{split_name}_iso_pr_auc": pr_auc,
        f"{split_name}_iso_vp": float(vp),
        f"{split_name}_iso_vn": float(vn),
        f"{split_name}_iso_fp": float(fp),
        f"{split_name}_iso_fn": float(fn),
    }


def train_models(
    corpus_path: str | Path = "data/raw/corpus.jsonl",
    labels_path: str | Path = "data/annotated/labels.csv",
    output_dir: str | Path = "artifacts/models",
    seed: int = 42,
) -> dict[str, float]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(Path(corpus_path), Path(labels_path))
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, seed=seed)

    # Isolation Forest sur le trafic normal uniquement
    normal_mask = y_train == "NORMAL"
    iso = IsolationForest(contamination=0.05, random_state=seed)
    iso.fit(X_train.loc[normal_mask])

    # Random Forest multi-classes
    rf = RandomForestClassifier(
        n_estimators=200, random_state=seed, class_weight="balanced"
    )
    rf.fit(X_train, y_train)

    val_pred = rf.predict(X_val)
    test_pred = rf.predict(X_test)

    metrics: dict[str, float] = {
        "val_macro_f1": float(
            f1_score(y_val, val_pred, average="macro", zero_division=0)
        ),
        "test_macro_f1": float(
            f1_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
    }

    # Evaluation binaire Isolation Forest (NORMAL vs ATTAQUE) sur val puis test
    metrics.update(_eval_isolation_forest_binary(iso, X_val, y_val, "val"))
    metrics.update(_eval_isolation_forest_binary(iso, X_test, y_test, "test"))

    # Sauvegarde des modeles et metadonnees
    joblib.dump(iso, out_dir / "isolation_forest.joblib")
    joblib.dump(rf, out_dir / "random_forest.joblib")
    (out_dir / "feature_columns.json").write_text(
        json.dumps(list(FEATURE_COLUMNS), indent=2), encoding="utf-8"
    )

    # Rapports Random Forest (multi-classes)
    labels_present = [lbl for lbl in CLASS_LABELS if lbl in set(y_test) | set(test_pred)]
    if not labels_present:
        labels_present = sorted(set(y_test) | set(test_pred))

    rf_cm = confusion_matrix(y_test, test_pred, labels=labels_present)
    rf_report_lines = [
        classification_report(
            y_test, test_pred, labels=labels_present, digits=4, zero_division=0
        ),
        "Confusion Matrix (rows=true, cols=pred):",
        f"Labels: {labels_present}",
        np.array2string(rf_cm),
    ]
    (out_dir / "test_report.txt").write_text(
        "\n".join(rf_report_lines), encoding="utf-8"
    )

    # Rapport Isolation Forest (binaire : NORMAL vs ATTAQUE)
    y_test_bin = np.where(y_test == "NORMAL", 0, 1)
    y_pred_bin = np.where(iso.predict(X_test) == -1, 1, 0)
    iso_cm = confusion_matrix(y_test_bin, y_pred_bin, labels=[0, 1])
    iso_report_lines = [
        classification_report(
            y_test_bin,
            y_pred_bin,
            target_names=["NORMAL", "ATTAQUE"],
            digits=4,
            zero_division=0,
        ),
        "Binary Confusion Matrix (rows=true, cols=pred) [NORMAL, ATTAQUE]:",
        np.array2string(iso_cm),
    ]
    (out_dir / "iso_test_report.txt").write_text(
        "\n".join(iso_report_lines), encoding="utf-8"
    )

    # Resume JSON auditable
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics