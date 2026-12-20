from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("SENTINEL_API_URL", "http://127.0.0.1:8000")
DEFAULT_METRICS_FALLBACK = Path("artifacts/models/metrics.json")
DEFAULT_BASELINE_CMP_FALLBACK = Path("artifacts/models/baseline_comparison.json")

PRIORITY_ORDER = {
    "CRITIQUE": 0,
    "ESCALADE_ISO": 1,
    "A_VERIFIER": 2,
    "NORMAL": 3,
}


def _fetch_json(url: str, timeout: float = 5.0) -> tuple[bool, Any, str | None]:
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code >= 400:
            return False, None, f"HTTP {resp.status_code} : {resp.text}"
        return True, resp.json(), None
    except requests.RequestException as exc:
        return False, None, str(exc)


def _post_predict(
    api_url: str,
    windows: list[dict[str, Any]],
    include_baseline: bool = True,
    timeout: float = 15.0,
) -> tuple[bool, Any, str | None]:
    payload = {"windows": windows, "include_baseline": include_baseline}
    try:
        resp = requests.post(f"{api_url}/predict/windows", json=payload, timeout=timeout)
        if resp.status_code >= 400:
            return False, None, f"HTTP {resp.status_code} : {resp.text}"
        return True, resp.json(), None
    except requests.RequestException as exc:
        return False, None, str(exc)


def _sample_windows() -> list[dict[str, Any]]:
    """Jeu de fenetres d'exemple pour tester l'UI sans attendre un fichier."""
    return [
        {
            "identity": "arn:aws:iam::123456789012:user/svc-ci",
            "window_start": "2026-12-19T10:00:00Z",
            "features": {
                "event_count": 18.0,
                "failed_auth_ratio": 0.05,
                "access_denied_count": 1.0,
                "privilege_escalation_events": 0.0,
                "unique_regions": 1.0,
                "root_events": 0.0,
            },
        },
        {
            "identity": "arn:aws:iam::123456789012:user/dev-alice",
            "window_start": "2026-12-19T10:10:00Z",
            "features": {
                "event_count": 65.0,
                "failed_auth_ratio": 0.58,
                "access_denied_count": 28.0,
                "privilege_escalation_events": 4.0,
                "unique_regions": 4.0,
                "root_events": 0.0,
            },
        },
        {
            "identity": "arn:aws:iam::123456789012:root",
            "window_start": "2026-12-19T10:20:00Z",
            "features": {
                "event_count": 12.0,
                "failed_auth_ratio": 0.10,
                "access_denied_count": 2.0,
                "privilege_escalation_events": 1.0,
                "unique_regions": 2.0,
                "root_events": 1.0,
            },
        },
    ]


def _parse_uploaded_windows(raw_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Convertit un CSV ou JSONL de fenetres en charge utile API."""
    meta_cols = {"identity", "window_start"}
    if filename.endswith(".jsonl"):
        records = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(records)
    else:
        df = pd.read_csv(pd.io.common.BytesIO(raw_bytes))

    if "identity" not in df.columns or "window_start" not in df.columns:
        raise ValueError("Le fichier doit contenir les colonnes 'identity' et 'window_start'.")

    feature_cols = [c for c in df.columns if c not in meta_cols]
    windows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        feats: dict[str, float] = {}
        for col in feature_cols:
            val = pd.to_numeric(row[col], errors="coerce")
            feats[col] = 0.0 if pd.isna(val) else float(val)
        windows.append(
            {
                "identity": str(row["identity"]),
                "window_start": str(row["window_start"]),
                "features": feats,
            }
        )
    return windows


def main() -> None:
    st.set_page_config(
        page_title="CloudTrail Sentinel — SOC Console",
        layout="wide",
    )
    st.title("CloudTrail Sentinel — Console SOC")
    st.caption("Comparaison Règles heuristiques · Isolation Forest · Random Forest")

    with st.sidebar:
        st.header("Connexion API")
        api_url = st.text_input("URL FastAPI", value=DEFAULT_API_URL).rstrip("/")
        include_baseline = st.checkbox("Inclure baseline heuristique", value=True)

        ok_health, health_data, health_err = _fetch_json(f"{api_url}/health")
        if ok_health and isinstance(health_data, dict):
            status = health_data.get("status", "unknown")
            st.success(f"API : {status} ({health_data.get('feature_count', 0)} features)")
        else:
            st.error(f"API indisponible : {health_err}")

        st.divider()
        st.header("Source des fenêtres")
        uploaded = st.file_uploader("Charger CSV ou JSONL", type=["csv", "jsonl"])
        run_btn = st.button("Lancer l'analyse", type="primary", use_container_width=True)

    if "predictions_df" not in st.session_state:
        st.session_state.predictions_df = pd.DataFrame()
    if "source_windows" not in st.session_state:
        st.session_state.source_windows = _sample_windows()

    if run_btn:
        try:
            windows = (
                _parse_uploaded_windows(uploaded.getvalue(), uploaded.name)
                if uploaded is not None
                else _sample_windows()
            )
            st.session_state.source_windows = windows
            ok_pred, pred_data, pred_err = _post_predict(
                api_url, windows, include_baseline=include_baseline
            )
            if not ok_pred:
                st.error(f"Échec de l'inférence : {pred_err}")
            else:
                df_pred = pd.DataFrame(pred_data)
                if not df_pred.empty and "soc_priority" in df_pred.columns:
                    df_pred["_prio_rank"] = df_pred["soc_priority"].map(PRIORITY_ORDER).fillna(99)
                    df_pred = df_pred.sort_values(
                        ["_prio_rank", "rf_confidence"], ascending=[True, False]
                    ).drop(columns=["_prio_rank"])
                st.session_state.predictions_df = df_pred
        except Exception as exc:
            st.error(f"Erreur de préparation des données : {exc}")

    tab_alerts, tab_inspect, tab_audit = st.tabs(
        ["File d'alertes", "Inspection fenêtre", "Audit & Soutenance"]
    )

    # Onglet 1 : File d'alertes
    with tab_alerts:
        df_pred = st.session_state.predictions_df
        if df_pred.empty:
            st.info("Clique sur **Lancer l'analyse** dans la barre latérale (démo ou fichier).")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Fenêtres analysées", len(df_pred))
            c2.metric("CRITIQUE", int((df_pred["soc_priority"] == "CRITIQUE").sum()))
            c3.metric("ESCALADE_ISO", int((df_pred["soc_priority"] == "ESCALADE_ISO").sum()))
            c4.metric("A_VERIFIER", int((df_pred["soc_priority"] == "A_VERIFIER").sum()))

            priorities = sorted(df_pred["soc_priority"].dropna().unique().tolist())
            selected_prio = st.multiselect(
                "Filtrer par priorité SOC", options=priorities, default=priorities
            )
            filtered = df_pred[df_pred["soc_priority"].isin(selected_prio)]
            st.dataframe(filtered, use_container_width=True, hide_index=True)

    # Onglet 2 : Inspection fenêtre
    with tab_inspect:
        df_pred = st.session_state.predictions_df
        if df_pred.empty:
            st.info("Aucune fenêtre chargée pour l'inspection.")
        else:
            options = [
                f"{r['identity']} | {r['window_start']}" for _, r in df_pred.iterrows()
            ]
            choice = st.selectbox("Choisir une fenêtre", options)
            idx = options.index(choice)
            row = df_pred.iloc[idx]

            col_rule, col_iso, col_rf = st.columns(3)
            with col_rule:
                st.subheader("Baseline (Règles)")
                st.write("Label :", row.get("rule_label"))
                st.write("Score :", row.get("rule_score"))
                st.write("Règles :", row.get("triggered_rules") or "Aucune")
            with col_iso:
                st.subheader("Isolation Forest")
                st.write("Anomalie :", row.get("is_anomaly_iso"))
                st.write("Score :", row.get("iso_score"))
            with col_rf:
                st.subheader("Random Forest")
                st.write("Label :", row.get("rf_label"))
                st.write("Confiance :", row.get("rf_confidence"))
                st.write("Priorité SOC :", row.get("soc_priority"))

    # Onglet 3 : Audit & Soutenance
    with tab_audit:
        ok_m, metrics_payload, err_m = _fetch_json(f"{api_url}/metrics")
        if ok_m and isinstance(metrics_payload, dict):
            ml_metrics = metrics_payload.get("ml_metrics", {})
            st.subheader("Métriques ML (`metrics.json`)")
            st.json(ml_metrics)

            if "baseline_comparison" in metrics_payload:
                st.subheader("Comparaison Baseline vs ML")
                st.json(metrics_payload["baseline_comparison"])

            if "rf_test_report" in metrics_payload:
                st.subheader("Rapport de test Random Forest")
                st.code(metrics_payload["rf_test_report"], language="text")
        else:
            st.warning(f"API `/metrics` indisponible ({err_m}) — tentative de lecture locale.")
            if DEFAULT_METRICS_FALLBACK.exists():
                st.json(json.loads(DEFAULT_METRICS_FALLBACK.read_text(encoding="utf-8")))
            if DEFAULT_BASELINE_CMP_FALLBACK.exists():
                st.json(json.loads(DEFAULT_BASELINE_CMP_FALLBACK.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()