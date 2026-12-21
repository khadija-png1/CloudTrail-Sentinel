from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("SENTINEL_API_URL", "http://127.0.0.1:8000")
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_METRICS_FALLBACK = REPO_ROOT / "artifacts/models/metrics.json"
DEFAULT_BASELINE_CMP_FALLBACK = REPO_ROOT / "artifacts/models/baseline_comparison.json"
DEFAULT_AUDIT_LOG = REPO_ROOT / "artifacts/audit_decisions.jsonl"

PRIORITY_ORDER = {
    "CRITIQUE": 0,
    "ESCALADE_ISO": 1,
    "A_VERIFIER": 2,
    "NORMAL": 3,
}

PRIORITY_STYLE = {
    "CRITIQUE": ("#ef4444", "rgba(239, 68, 68, 0.16)", "#fecaca"),
    "ESCALADE_ISO": ("#f97316", "rgba(249, 115, 22, 0.16)", "#fed7aa"),
    "A_VERIFIER": ("#eab308", "rgba(234, 179, 8, 0.16)", "#fef08a"),
    "NORMAL": ("#22c55e", "rgba(34, 197, 94, 0.16)", "#bbf7d0"),
}

IDENTITY_ALIASES = ("identity", "user", "principal", "iam_identity", "actor")
WINDOW_ALIASES = ("window_start", "timestamp", "window", "event_time")


def _inject_soc_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 0.9rem;
                padding-bottom: 2.2rem;
                max-width: 1420px;
            }
            .soc-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                padding: 1rem 1.35rem;
                border-radius: 14px;
                background: linear-gradient(135deg, #0f172a 0%, #17253b 100%);
                border: 1px solid rgba(148, 163, 184, 0.22);
                margin-bottom: 0.95rem;
            }
            .soc-title {
                font-size: 1.48rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: #f8fafc;
                margin: 0;
            }
            .soc-subtitle {
                font-size: 0.86rem;
                color: #94a3b8;
                margin: 0.2rem 0 0 0;
            }
            .soc-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.36rem 0.8rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                border: 1px solid rgba(56, 189, 248, 0.35);
                background: #090e1a;
                color: #e2e8f0;
                white-space: nowrap;
            }
            .kpi-card {
                padding: 0.88rem 1.05rem;
                border-radius: 12px;
                background: #111827;
                border: 1px solid rgba(148, 163, 184, 0.18);
            }
            .kpi-label {
                font-size: 0.72rem;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                color: #94a3b8;
                margin-bottom: 0.28rem;
            }
            .kpi-value {
                font-size: 1.58rem;
                font-weight: 700;
                color: #f8fafc;
                line-height: 1.1;
            }
            .consensus-banner {
                padding: 0.75rem 1rem;
                border-radius: 10px;
                background: #111827;
                border-left: 4px solid #38bdf8;
                border-top: 1px solid rgba(148, 163, 184, 0.15);
                border-right: 1px solid rgba(148, 163, 184, 0.15);
                border-bottom: 1px solid rgba(148, 163, 184, 0.15);
                color: #e2e8f0;
                font-size: 0.9rem;
                margin-bottom: 0.9rem;
            }
            .engine-card {
                padding: 1.05rem 1.15rem;
                border-radius: 12px;
                background: #111827;
                border: 1px solid rgba(148, 163, 184, 0.2);
                min-height: 210px;
            }
            .engine-tag {
                font-size: 0.7rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #38bdf8;
                font-weight: 700;
                margin-bottom: 0.3rem;
            }
            .engine-title {
                font-size: 1.05rem;
                font-weight: 700;
                color: #f8fafc;
                margin-bottom: 0.75rem;
            }
            .kv-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                padding: 0.42rem 0;
                border-bottom: 1px dashed rgba(148, 163, 184, 0.16);
                font-size: 0.88rem;
            }
            .kv-row:last-child { border-bottom: none; }
            .kv-key { color: #94a3b8; }
            .kv-val { color: #f8fafc; font-weight: 600; text-align: right; }
            .prio-badge {
                display: inline-block;
                padding: 0.24rem 0.65rem;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.03em;
            }
            .audit-meta {
                font-size: 0.84rem;
                color: #cbd5e1;
                background: #111827;
                border: 1px solid rgba(148, 163, 184, 0.2);
                border-radius: 10px;
                padding: 0.68rem 0.95rem;
                margin-bottom: 0.75rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _priority_badge_html(priority: str) -> str:
    accent, bg, fg = PRIORITY_STYLE.get(
        priority, ("#64748b", "rgba(100, 116, 139, 0.16)", "#e2e8f0")
    )
    return (
        f'<span class="prio-badge" style="background:{bg};color:{fg};'
        f'border:1px solid {accent};">{priority}</span>'
    )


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
    timeout: float = 25.0,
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


def _resolve_col(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    lowered = {c.strip().lower(): c for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _parse_uploaded_windows(raw_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    if filename.lower().endswith(".jsonl"):
        records = [
            json.loads(line)
            for line in raw_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        df = pd.DataFrame(records)
    else:
        df = pd.read_csv(pd.io.common.BytesIO(raw_bytes))

    cols = [str(c) for c in df.columns]
    id_col = _resolve_col(cols, IDENTITY_ALIASES)
    win_col = _resolve_col(cols, WINDOW_ALIASES)

    missing: list[str] = []
    if id_col is None:
        missing.append("identity")
    if win_col is None:
        missing.append("window_start")
    if missing:
        raise ValueError(
            f"Colonnes manquantes : {', '.join(missing)} · "
            f"Détectées : {', '.join(cols[:6])}{'...' if len(cols) > 6 else ''}"
        )

    meta_cols = {id_col, win_col}
    feature_cols = [c for c in cols if c not in meta_cols]
    windows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        feats: dict[str, float] = {}
        for col in feature_cols:
            val = pd.to_numeric(row[col], errors="coerce")
            feats[col] = 0.0 if pd.isna(val) else float(val)
        windows.append(
            {
                "identity": str(row[id_col]).strip(),
                "window_start": str(row[win_col]).strip(),
                "features": feats,
            }
        )
    return windows


def _load_audit_entries(path: Path, limit: int = 150) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows[-limit:])
    df = df.iloc[::-1].reset_index(drop=True)
    if "payload_sha256" in df.columns:
        df["payload_sha256_short"] = df["payload_sha256"].astype(str).str[:12] + "..."
    return df


def _render_kpi(label: str, value: int | str, accent: str = "#38bdf8") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _priority_chart(df: pd.DataFrame) -> alt.Chart:
    counts = (
        df["soc_priority"]
        .value_counts()
        .rename_axis("priorite")
        .reset_index(name="nombre")
    )
    domain = ["CRITIQUE", "ESCALADE_ISO", "A_VERIFIER", "NORMAL"]
    range_colors = ["#ef4444", "#f97316", "#eab308", "#22c55e"]
    return (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X(
                "priorite:N",
                sort=domain,
                title=None,
                axis=alt.Axis(labelColor="#cbd5e1", labelAngle=-20),
            ),
            y=alt.Y(
                "nombre:Q",
                title="Fenêtres",
                axis=alt.Axis(labelColor="#cbd5e1", titleColor="#94a3b8"),
            ),
            color=alt.Color(
                "priorite:N",
                scale=alt.Scale(domain=domain, range=range_colors),
                legend=None,
            ),
            tooltip=["priorite", "nombre"],
        )
        .properties(height=270, background="transparent")
        .configure_view(strokeOpacity=0)
    )


def _consensus_message(row: pd.Series) -> tuple[str, str]:
    rule_anom = bool(row.get("is_anomaly_rule"))
    iso_anom = bool(row.get("is_anomaly_iso"))
    rf_label = str(row.get("rf_label", "NORMAL")).upper()
    rf_anom = rf_label != "NORMAL"

    active = [
        name
        for name, flag in [
            ("Règles", rule_anom),
            ("Isolation Forest", iso_anom),
            ("Random Forest", rf_anom),
        ]
        if flag
    ]
    if not active:
        return (
            "#22c55e",
            "Consensus NORMAL : aucun des 3 moteurs ne signale d'anomalie sur cette fenêtre.",
        )
    if len(active) == 1 and iso_anom and not rule_anom and not rf_anom:
        return (
            "#f97316",
            "Désaccord utile (escalade de précaution) : Isolation Forest détecte un écart comportemental alors que Règles et Random Forest restent sur NORMAL.",
        )
    return (
        "#ef4444",
        f"Signal multi-moteur ({', '.join(active)}) : revue SOC prioritaire recommandée.",
    )


def main() -> None:
    st.set_page_config(
        page_title="CloudTrail Sentinel — SOC Console",
        page_icon="🛡️",
        layout="wide",
    )
    _inject_soc_css()

    if "predictions_df" not in st.session_state:
        st.session_state.predictions_df = pd.DataFrame()
    if "source_windows" not in st.session_state:
        st.session_state.source_windows = _sample_windows()
    if "source_label" not in st.session_state:
        st.session_state.source_label = "Jeu démo intégré"
    if "schema_warning" not in st.session_state:
        st.session_state.schema_warning = None

    with st.sidebar:
        st.markdown("### Connexion & Pipeline")
        api_url = st.text_input("URL FastAPI", value=DEFAULT_API_URL).rstrip("/")
        include_baseline = st.checkbox("Inclure baseline heuristique", value=True)

        ok_health, health_data, health_err = _fetch_json(f"{api_url}/health")
        api_healthy = False
        if ok_health and isinstance(health_data, dict):
            status = str(health_data.get("status", "unknown")).lower()
            feat_count = health_data.get("feature_count", 0)
            err_msg = health_data.get("error")
            if status == "ok" and health_data.get("models_loaded"):
                api_healthy = True
                st.success(f"API opérationnelle · {feat_count} features")
            else:
                st.warning(f"API dégradée ({feat_count} features)")
                if err_msg:
                    st.caption(f"Détail : {err_msg}")
        else:
            st.error(f"API indisponible : {health_err}")

        st.divider()
        st.markdown("### Source des fenêtres")
        uploaded = st.file_uploader("Charger CSV ou JSONL", type=["csv", "jsonl"])
        if uploaded is not None:
            st.caption(f"Fichier : `{uploaded.name}`")
            try:
                preview_windows = _parse_uploaded_windows(
                    uploaded.getvalue(), uploaded.name
                )
                st.session_state.schema_warning = None
                st.caption(
                    f"Schéma valide : {len(preview_windows)} fenêtres · "
                    f"{len(preview_windows[0]['features']) if preview_windows else 0} features"
                )
            except Exception as exc:
                st.session_state.schema_warning = str(exc)
                st.warning(f"Vérification schéma : {exc}")
        else:
            st.session_state.schema_warning = None

        run_btn = st.button(
            "Lancer l'analyse",
            type="primary",
            use_container_width=True,
            disabled=not api_healthy,
        )
        if not api_healthy:
            st.caption("Démarre l'API dans `.venv` avec les modèles chargés.")

    if run_btn:
        try:
            if uploaded is not None:
                windows = _parse_uploaded_windows(uploaded.getvalue(), uploaded.name)
                source_label = uploaded.name
            else:
                windows = _sample_windows()
                source_label = "Jeu démo intégré"

            st.session_state.schema_warning = None
            st.session_state.source_windows = windows
            st.session_state.source_label = source_label
            with st.spinner("Analyse des fenêtres IAM en cours..."):
                ok_pred, pred_data, pred_err = _post_predict(
                    api_url, windows, include_baseline=include_baseline
                )
            if not ok_pred:
                st.error(f"Échec de l'inférence : {pred_err}")
            else:
                df_pred = pd.DataFrame(pred_data)
                if not df_pred.empty and "soc_priority" in df_pred.columns:
                    df_pred["_prio_rank"] = (
                        df_pred["soc_priority"].map(PRIORITY_ORDER).fillna(99)
                    )
                    sort_cols = ["_prio_rank"]
                    ascending = [True]
                    if "rf_confidence" in df_pred.columns:
                        sort_cols.append("rf_confidence")
                        ascending.append(False)
                    df_pred = df_pred.sort_values(sort_cols, ascending=ascending).drop(
                        columns=["_prio_rank"]
                    )
                st.session_state.predictions_df = df_pred.reset_index(drop=True)
        except Exception as exc:
            st.session_state.schema_warning = str(exc)

    badge_text = "API OK" if api_healthy else "API DÉGRADÉE"
    badge_color = "#22c55e" if api_healthy else "#f59e0b"
    st.markdown(
        f"""
        <div class="soc-header">
            <div>
                <h1 class="soc-title">CloudTrail Sentinel — Console SOC</h1>
                <p class="soc-subtitle">Détection IAM Cloud · Règles heuristiques · Isolation Forest · Random Forest</p>
            </div>
            <div class="soc-pill">
                <span style="width:8px;height:8px;border-radius:50%;background:{badge_color};display:inline-block;"></span>
                {badge_text} · {st.session_state.source_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.schema_warning:
        w_col1, w_col2 = st.columns([4, 1.2])
        with w_col1:
            st.warning(
                f"Fichier non scoré — {st.session_state.schema_warning}. "
                "Les résultats affichés restent ceux de la dernière analyse valide."
            )
        with w_col2:
            if st.button("Utiliser le jeu démo", use_container_width=True):
                st.session_state.schema_warning = None
                st.session_state.source_windows = _sample_windows()
                st.session_state.source_label = "Jeu démo intégré"
                ok_pred, pred_data, pred_err = _post_predict(
                    api_url, _sample_windows(), include_baseline=include_baseline
                )
                if ok_pred:
                    df_pred = pd.DataFrame(pred_data)
                    if not df_pred.empty and "soc_priority" in df_pred.columns:
                        df_pred["_prio_rank"] = (
                            df_pred["soc_priority"].map(PRIORITY_ORDER).fillna(99)
                        )
                        df_pred = df_pred.sort_values("_prio_rank").drop(
                            columns=["_prio_rank"]
                        )
                    st.session_state.predictions_df = df_pred.reset_index(drop=True)
                else:
                    st.error(f"Échec démo : {pred_err}")

    tab_alerts, tab_inspect, tab_audit = st.tabs(
        ["File d'alertes", "Inspection fenêtre", "Audit & Soutenance"]
    )

    # Onglet 1 : File d'alertes
    with tab_alerts:
        df_pred = st.session_state.predictions_df
        if df_pred.empty:
            st.info(
                "Charge un fichier CSV/JSONL (avec `identity` et `window_start`) ou clique sur **Lancer l'analyse**."
            )
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                _render_kpi("Fenêtres", len(df_pred), "#38bdf8")
            with k2:
                _render_kpi("Critique", int((df_pred["soc_priority"] == "CRITIQUE").sum()), "#ef4444")
            with k3:
                _render_kpi("Escalade ISO", int((df_pred["soc_priority"] == "ESCALADE_ISO").sum()), "#f97316")
            with k4:
                _render_kpi("À vérifier", int((df_pred["soc_priority"] == "A_VERIFIER").sum()), "#eab308")
            with k5:
                _render_kpi("Normal", int((df_pred["soc_priority"] == "NORMAL").sum()), "#22c55e")

            st.markdown("")
            f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2, 1.2, 1])
            priorities = sorted(df_pred["soc_priority"].dropna().unique().tolist())
            with f_col1:
                selected_prio = st.multiselect(
                    "Priorité SOC", options=priorities, default=priorities
                )
            with f_col2:
                query = st.text_input(
                    "Filtrer par identité IAM", placeholder="root, bouallaoui_khadija..."
                )
            with f_col3:
                st.markdown("<br>", unsafe_allow_html=True)
                only_alerts = st.checkbox("Alertes uniquement", value=False)
            with f_col4:
                st.markdown("<br>", unsafe_allow_html=True)
                filtered = df_pred[df_pred["soc_priority"].isin(selected_prio)].copy()
                if only_alerts:
                    filtered = filtered[filtered["soc_priority"] != "NORMAL"]
                if query.strip():
                    filtered = filtered[
                        filtered["identity"]
                        .astype(str)
                        .str.contains(query.strip(), case=False, na=False)
                    ]
                st.download_button(
                    "Export CSV",
                    data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name="cloudtrail_sentinel_alerts.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            table_col, chart_col = st.columns([3.2, 1.2])
            with table_col:
                column_config = {
                    "rf_confidence": st.column_config.NumberColumn("Confiance RF", format="%.2f"),
                    "iso_score": st.column_config.NumberColumn("Score ISO", format="%.3f"),
                }
                st.dataframe(
                    filtered,
                    use_container_width=True,
                    hide_index=True,
                    column_config=column_config,
                )
            with chart_col:
                st.caption("Répartition par priorité")
                if not filtered.empty:
                    st.altair_chart(_priority_chart(filtered), use_container_width=True)
                else:
                    st.caption("Aucune ligne après filtre.")

    # Onglet 2 : Inspection fenêtre
    with tab_inspect:
        df_pred = st.session_state.predictions_df
        if df_pred.empty:
            st.info("Aucune fenêtre chargée pour l'inspection.")
        else:
            options = [
                f"{r['identity']}  ·  {r['window_start']}  [{r['soc_priority']}]"
                for _, r in df_pred.iterrows()
            ]
            choice = st.selectbox("Choisir une fenêtre", options)
            idx = options.index(choice)
            row = df_pred.iloc[idx]

            st.markdown(
                f"**Identité :** `{row['identity']}` &nbsp;|&nbsp; "
                f"**Fenêtre :** `{row['window_start']}` &nbsp;|&nbsp; "
                f"{_priority_badge_html(str(row['soc_priority']))}",
                unsafe_allow_html=True,
            )
            st.markdown("")

            border_color, consensus_msg = _consensus_message(row)
            st.markdown(
                f'<div class="consensus-banner" style="border-left-color:{border_color};">{consensus_msg}</div>',
                unsafe_allow_html=True,
            )

            col_rule, col_iso, col_rf = st.columns(3)
            with col_rule:
                st.markdown(
                    f"""
                    <div class="engine-card">
                        <div class="engine-tag">Baseline déterministe</div>
                        <div class="engine-title">Règles heuristiques</div>
                        <div class="kv-row"><span class="kv-key">Label</span><span class="kv-val">{row.get("rule_label")}</span></div>
                        <div class="kv-row"><span class="kv-key">Score</span><span class="kv-val">{row.get("rule_score")}</span></div>
                        <div class="kv-row"><span class="kv-key">Anomalie</span><span class="kv-val">{row.get("is_anomaly_rule")}</span></div>
                        <div class="kv-row"><span class="kv-key">Règles</span><span class="kv-val">{row.get("triggered_rules") or "Aucune"}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_iso:
                st.markdown(
                    f"""
                    <div class="engine-card">
                        <div class="engine-tag">Non supervisé</div>
                        <div class="engine-title">Isolation Forest</div>
                        <div class="kv-row"><span class="kv-key">Anomalie</span><span class="kv-val">{row.get("is_anomaly_iso")}</span></div>
                        <div class="kv-row"><span class="kv-key">Score</span><span class="kv-val">{row.get("iso_score")}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_rf:
                st.markdown(
                    f"""
                    <div class="engine-card">
                        <div class="engine-tag">Supervisé</div>
                        <div class="engine-title">Random Forest</div>
                        <div class="kv-row"><span class="kv-key">Label</span><span class="kv-val">{row.get("rf_label")}</span></div>
                        <div class="kv-row"><span class="kv-key">Confiance</span><span class="kv-val">{row.get("rf_confidence")}</span></div>
                        <div class="kv-row"><span class="kv-key">Priorité SOC</span><span class="kv-val">{row.get("soc_priority")}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            matched_feats = next(
                (
                    w.get("features", {})
                    for w in st.session_state.source_windows
                    if str(w.get("identity")) == str(row["identity"])
                    and str(w.get("window_start")) == str(row["window_start"])
                ),
                None,
            )
            if matched_feats:
                st.markdown("#### Features d'entrée de la fenêtre")
                st.dataframe(
                    pd.DataFrame([matched_feats]), use_container_width=True, hide_index=True
                )

    # Onglet 3 : Audit & Soutenance
    with tab_audit:
        st.subheader("Journal d'audit des décisions")
        audit_df = _load_audit_entries(DEFAULT_AUDIT_LOG, limit=150)
        if audit_df.empty:
            st.info(
                "Aucune entrée d'audit enregistrée pour l'instant (démarrage à froid ou aucun appel `/predict/windows`)."
            )
        else:
            a_left, a_right = st.columns([3.5, 1])
            with a_left:
                st.markdown(
                    f'<div class="audit-meta"><strong>Fichier :</strong> <code>artifacts/audit_decisions.jsonl</code> · '
                    f'<strong>Entrées affichées :</strong> {len(audit_df)} · '
                    f'<strong>Note :</strong> <code>risk_score</code> est <code>None</code> sur la version actuelle.</div>',
                    unsafe_allow_html=True,
                )
            with a_right:
                st.download_button(
                    "Télécharger JSONL",
                    data=DEFAULT_AUDIT_LOG.read_bytes(),
                    file_name="audit_decisions.jsonl",
                    mime="application/jsonl",
                    use_container_width=True,
                )

            if "decision" in audit_df.columns:
                decisions = sorted(audit_df["decision"].dropna().unique().tolist())
                selected_dec = st.multiselect(
                    "Filtrer le journal par décision",
                    options=decisions,
                    default=decisions,
                )
                audit_view = audit_df[audit_df["decision"].isin(selected_dec)]
            else:
                audit_view = audit_df

            display_cols = [
                c
                for c in [
                    "timestamp_utc",
                    "source",
                    "decision",
                    "model_version",
                    "payload_sha256_short",
                    "risk_score",
                ]
                if c in audit_view.columns
            ]
            st.dataframe(
                audit_view[display_cols], use_container_width=True, hide_index=True
            )

        st.divider()
        ok_m, metrics_payload, err_m = _fetch_json(f"{api_url}/metrics")
        if ok_m and isinstance(metrics_payload, dict):
            ml_metrics = metrics_payload.get("ml_metrics", {})
            st.subheader("Métriques ML (`metrics.json`)")
            if isinstance(ml_metrics, dict) and ml_metrics:
                m_cols = st.columns(min(4, len(ml_metrics)))
                for i, (k, v) in enumerate(list(ml_metrics.items())[:4]):
                    val_str = f"{v:.3f}" if isinstance(v, float) else str(v)
                    m_cols[i].metric(k, val_str)
            st.json(ml_metrics)

            if "baseline_comparison" in metrics_payload:
                st.subheader("Comparaison Baseline vs ML")
                st.json(metrics_payload["baseline_comparison"])

            if "rf_test_report" in metrics_payload:
                st.subheader("Rapport de test Random Forest")
                st.code(metrics_payload["rf_test_report"], language="text")
        else:
            st.warning(f"API `/metrics` indisponible ({err_m}) — lecture locale si présente.")
            if DEFAULT_METRICS_FALLBACK.exists():
                st.json(json.loads(DEFAULT_METRICS_FALLBACK.read_text(encoding="utf-8")))
            if DEFAULT_BASELINE_CMP_FALLBACK.exists():
                st.json(
                    json.loads(DEFAULT_BASELINE_CMP_FALLBACK.read_text(encoding="utf-8"))
                )


if __name__ == "__main__":
    main()