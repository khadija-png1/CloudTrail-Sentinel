from collections.abc import Iterable
from datetime import datetime
from typing import Any

import pandas as pd

from .config import (
    FEATURE_COLUMNS,
    IDENTITY_PROFILES,
    OFF_HOURS_END,
    OFF_HOURS_START,
    RECON_IAM_ACTIONS,
    SENSITIVE_IAM_ACTIONS,
    WINDOW_SIZE,
)
from .schemas import CloudTrailLog, FeatureWindowRecord

ACCESS_DENIED_CODES: frozenset[str] = frozenset(
    {"AccessDenied", "Client.UnauthorizedOperation"}
)
SENSITIVE_SET: frozenset[str] = frozenset(SENSITIVE_IAM_ACTIONS)
RECON_SET: frozenset[str] = frozenset(RECON_IAM_ACTIONS)


def _is_off_hours(ts: datetime, start: int = OFF_HOURS_START, end: int = OFF_HOURS_END) -> bool:
    """Retourne True si l'heure UTC appartient a la plage hors heures (ex. 22h-6h)."""
    hour = ts.hour
    if start > end:
        return hour >= start or hour < end
    return start <= hour < end


def validate_logs(raw_logs: Iterable[dict[str, Any] | CloudTrailLog]) -> list[CloudTrailLog]:
    """Valide une collection de logs bruts avec le schema Pydantic des 8 champs."""
    validated: list[CloudTrailLog] = []
    for item in raw_logs:
        if isinstance(item, CloudTrailLog):
            validated.append(item)
        else:
            validated.append(CloudTrailLog.model_validate(item))
    return validated


def build_feature_windows(
    logs: Iterable[dict[str, Any] | CloudTrailLog],
    window_size: str = WINDOW_SIZE,
    strict_schema: bool = False,
) -> pd.DataFrame:
    """Agrege les logs CloudTrail en fenetres (identity, window_start) et calcule FEATURE_COLUMNS."""
    records: list[dict[str, Any]] = []
    for item in logs:
        log = item if isinstance(item, CloudTrailLog) else CloudTrailLog.model_validate(item)
        identity = log.canonical_identity()
        profile = IDENTITY_PROFILES.get(identity)
        home_ips = set(profile.home_ips) if profile else set()
        expected_events = max(profile.expected_events_per_window, 1) if profile else 1

        records.append(
            {
                "identity": identity,
                "event_time": log.eventTime,
                "event_name": log.eventName,
                "source_ip": log.sourceIPAddress,
                "error_code": log.errorCode,
                "is_sensitive": int(log.eventName in SENSITIVE_SET),
                "is_recon": int(log.eventName in RECON_SET),
                "is_error": int(log.errorCode is not None),
                "is_access_denied": int(log.errorCode in ACCESS_DENIED_CODES),
                "is_off_hours": int(_is_off_hours(log.eventTime)),
                "is_new_ip": int(log.sourceIPAddress not in home_ips) if home_ips else 0,
                "expected_events": expected_events,
            }
        )

    output_columns = ["identity", "window_start", *FEATURE_COLUMNS]
    if not records:
        return pd.DataFrame(columns=output_columns)

    df = pd.DataFrame.from_records(records)
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df["window_start"] = df["event_time"].dt.floor(window_size)

    grouped = df.groupby(["identity", "window_start"], as_index=False)

    rows: list[dict[str, Any]] = []
    for (identity, window_start), grp in grouped:
        event_count = int(len(grp))
        sensitive_count = int(grp["is_sensitive"].sum())
        recon_count = int(grp["is_recon"].sum())
        error_count = int(grp["is_error"].sum())
        denied_count = int(grp["is_access_denied"].sum())
        unique_ips_count = int(grp["source_ip"].nunique())
        new_ip_flag = int(grp["is_new_ip"].max())
        off_hours_ratio = float(grp["is_off_hours"].mean())
        access_denied_ratio = float(denied_count / max(event_count, 1))

        expected_events = int(grp["expected_events"].iloc[0])
        volume_ratio = float(event_count / max(expected_events, 1))

        row = {
            "identity": identity,
            "window_start": window_start.to_pydatetime(),
            "event_count": event_count,
            "sensitive_action_count": sensitive_count,
            "recon_action_count": recon_count,
            "error_count": error_count,
            "access_denied_count": denied_count,
            "access_denied_ratio": round(access_denied_ratio, 6),
            "unique_ips_count": unique_ips_count,
            "new_ip_flag": new_ip_flag,
            "off_hours_ratio": round(off_hours_ratio, 6),
            "volume_ratio_to_baseline": round(volume_ratio, 6),
        }

        if strict_schema:
            validated_row = FeatureWindowRecord.model_validate(row)
            row = validated_row.model_dump()

        rows.append(row)

    result = pd.DataFrame.from_records(rows, columns=output_columns)
    result = result.sort_values(["window_start", "identity"]).reset_index(drop=True)
    return result