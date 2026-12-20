from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaselineThresholds:
    """Seuils heuristiques calibrables sur validation (jamais sur test)."""

    min_events_burst: float = 40.0
    min_failed_auth_ratio: float = 0.40
    min_denied_ratio: float = 0.35
    min_privilege_events: float = 3.0
    min_new_regions: float = 3.0
    min_root_events: float = 1.0


def _get_num(row: pd.Series, candidates: Iterable[str], default: float = 0.0) -> float:
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            try:
                return float(row[col])
            except (TypeError, ValueError):
                return default
    return default


def score_window_row(
    row: pd.Series, thresholds: BaselineThresholds = BaselineThresholds()
) -> tuple[str, float, list[str]]:
    """Applique des regles IAM deterministes sur une fenetre de 10 minutes."""
    reasons: list[str] = []
    score = 0.0

    event_count = _get_num(row, ("event_count", "total_events", "n_events"))
    failed_ratio = _get_num(
        row, ("failed_auth_ratio", "error_ratio", "access_denied_ratio")
    )
    denied_count = _get_num(row, ("access_denied_count", "denied_events"))
    priv_events = _get_num(
        row, ("privilege_escalation_events", "iam_write_count", "priv_events")
    )
    new_regions = _get_num(row, ("unique_regions", "distinct_regions", "region_count"))
    root_events = _get_num(row, ("root_events", "root_usage_count"))

    # Regle 1 : usage root ou escalade de privileges marquee
    if root_events >= thresholds.min_root_events:
        reasons.append("ROOT_ACTIVITY")
        score += 0.60

    if priv_events >= thresholds.min_privilege_events and denied_count > 0:
        reasons.append("IAM_PRIV_PROBE")
        score += 0.55

    # Regle 2 : rafale d'echecs / AccessDenied (enumeration ou brute force)
    if failed_ratio >= thresholds.min_failed_auth_ratio and event_count >= 10:
        reasons.append("HIGH_ERROR_RATIO")
        score += 0.50

    if denied_count / max(event_count, 1.0) >= thresholds.min_denied_ratio and event_count >= 10:
        reasons.append("ACCESS_DENIED_SPIKE")
        score += 0.40

    # Regle 3 : dispersion geographique inhabituelle + volume
    if new_regions >= thresholds.min_new_regions and event_count >= thresholds.min_events_burst:
        reasons.append("MULTI_REGION_BURST")
        score += 0.45

    if not reasons:
        return "NORMAL", 0.0, []

    # Mapping indicatif vers les scenarios connus (garde-fou : reste une heuristique)
    if "ROOT_ACTIVITY" in reasons or "IAM_PRIV_PROBE" in reasons:
        label = "S1-B"
    elif "MULTI_REGION_BURST" in reasons:
        label = "S1-C"
    else:
        label = "S1-A"

    return label, round(min(score, 1.0), 4), reasons


def predict_baseline_windows(
    features_df: pd.DataFrame,
    thresholds: BaselineThresholds = BaselineThresholds(),
) -> pd.DataFrame:
    """Retourne les predictions et justifications des regles par fenetre."""
    if features_df.empty:
        return pd.DataFrame(
            columns=[
                "identity",
                "window_start",
                "rule_label",
                "rule_score",
                "is_anomaly_rule",
                "triggered_rules",
            ]
        )

    labels: list[str] = []
    scores: list[float] = []
    triggered: list[str] = []

    for _, row in features_df.iterrows():
        lbl, sc, reasons = score_window_row(row, thresholds=thresholds)
        labels.append(lbl)
        scores.append(sc)
        triggered.append("|".join(reasons))

    out = pd.DataFrame(
        {
            "rule_label": labels,
            "rule_score": scores,
            "is_anomaly_rule": np.array(labels) != "NORMAL",
            "triggered_rules": triggered,
        },
        index=features_df.index,
    )

    for key in ("identity", "window_start"):
        if key in features_df.columns:
            out.insert(0, key, features_df[key].values)

    return out