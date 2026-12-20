from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..audit import append_audit_decision
from ..baseline import BaselineThresholds, predict_baseline_windows
from ..models import SentinelPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
AUDIT_PATH = ARTIFACTS_DIR / "audit_decisions.jsonl"


class WindowRecord(BaseModel):
    identity: str
    window_start: str
    features: dict[str, float] = Field(default_factory=dict)


class PredictWindowsRequest(BaseModel):
    windows: list[WindowRecord] = Field(default_factory=list)
    include_baseline: bool = True


class WindowPredictionResponse(BaseModel):
    identity: str
    window_start: str
    rf_label: str
    rf_confidence: float
    iso_score: float
    is_anomaly_iso: bool
    rule_label: str | None = None
    rule_score: float | None = None
    is_anomaly_rule: bool | None = None
    triggered_rules: str | None = None
    soc_priority: str


def _compute_soc_priority(
    rf_label: str, rf_confidence: float, is_anomaly_iso: bool
) -> str:
    if rf_label != "NORMAL" and rf_confidence >= 0.75:
        return "CRITIQUE"
    if rf_label != "NORMAL":
        return "A_VERIFIER"
    if is_anomaly_iso:
        return "ESCALADE_ISO"
    return "NORMAL"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = SentinelPredictor.from_artifacts(MODELS_DIR)
        app.state.model_error = None
    except Exception as exc:  # pragma: no cover
        app.state.predictor = None
        app.state.model_error = str(exc)
    yield


app = FastAPI(
    title="CloudTrail Sentinel API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    predictor: SentinelPredictor | None = app.state.predictor
    return {
        "status": "ok" if predictor is not None else "degraded",
        "models_loaded": predictor is not None,
        "artifacts_dir": str(MODELS_DIR),
        "feature_count": len(predictor.feature_columns) if predictor else 0,
        "error": app.state.model_error,
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    metrics_path = MODELS_DIR / "metrics.json"
    baseline_cmp_path = MODELS_DIR / "baseline_comparison.json"

    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json introuvable")

    payload: dict[str, Any] = {
        "ml_metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
    }
    if baseline_cmp_path.exists():
        payload["baseline_comparison"] = json.loads(
            baseline_cmp_path.read_text(encoding="utf-8")
        )

    report_path = MODELS_DIR / "test_report.txt"
    if report_path.exists():
        payload["rf_test_report"] = report_path.read_text(encoding="utf-8")

    return payload


@app.post("/predict/windows", response_model=list[WindowPredictionResponse])
def predict_windows_endpoint(req: PredictWindowsRequest) -> list[WindowPredictionResponse]:
    predictor: SentinelPredictor | None = app.state.predictor
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modeles non charges : {app.state.model_error}",
        )

    if not req.windows:
        return []

    rows: list[dict[str, Any]] = []
    for w in req.windows:
        row = {"identity": w.identity, "window_start": w.window_start}
        row.update(w.features)
        rows.append(row)

    features_df = pd.DataFrame(rows)

    try:
        ml_preds = predictor.predict_windows(features_df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    rule_preds: pd.DataFrame | None = None
    if req.include_baseline:
        rule_preds = predict_baseline_windows(features_df, BaselineThresholds())

    responses: list[WindowPredictionResponse] = []
    for i in range(len(ml_preds)):
        ml_row = ml_preds.iloc[i]
        rf_label = str(ml_row["rf_label"])
        rf_conf = float(ml_row["rf_confidence"])
        iso_score = float(ml_row["iso_score"])
        is_anom_iso = bool(ml_row["is_anomaly_iso"])

        rule_label = None
        rule_score = None
        is_anom_rule = None
        triggered_rules = None

        if rule_preds is not None:
            r_row = rule_preds.iloc[i]
            rule_label = str(r_row["rule_label"])
            rule_score = float(r_row["rule_score"])
            is_anom_rule = bool(r_row["is_anomaly_rule"])
            triggered_rules = str(r_row["triggered_rules"])

        item = WindowPredictionResponse(
            identity=str(ml_row["identity"]),
            window_start=str(ml_row["window_start"]),
            rf_label=rf_label,
            rf_confidence=rf_conf,
            iso_score=iso_score,
            is_anomaly_iso=is_anom_iso,
            rule_label=rule_label,
            rule_score=rule_score,
            is_anomaly_rule=is_anom_rule,
            triggered_rules=triggered_rules,
            soc_priority=_compute_soc_priority(rf_label, rf_conf, is_anom_iso),
        )
        responses.append(item)

        win_req = req.windows[i] if i < len(req.windows) else None
        payload_dict = {
            "identity": item.identity,
            "window_start": item.window_start,
            "include_baseline": req.include_baseline,
            "features": win_req.features if win_req is not None else {},
        }
        result_dict = {
            "decision": item.soc_priority,
            "rf_label": item.rf_label,
            "rf_confidence": item.rf_confidence,
            "iso_score": item.iso_score,
            "is_anomaly_iso": item.is_anomaly_iso,
            "rule_label": item.rule_label,
            "triggered_rules": item.triggered_rules,
            "model_version": "rf+iso_v0.1.0",
        }
        append_audit_decision(
            payload=payload_dict,
            result=result_dict,
            source_name="api:/predict/windows",
            audit_path=AUDIT_PATH,
        )

    return responses