from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import FEATURE_COLUMNS, REQUIRED_LOG_FIELDS, SCENARIO_LABELS

ScenarioLabel = Literal["NORMAL", "S1-A", "S1-B", "S1-C"]


class UserIdentity(BaseModel):
    """Identite AWS a l'origine de l'evenement CloudTrail."""

    model_config = ConfigDict(extra="allow")

    type: str = Field(..., min_length=1)
    userName: str | None = None
    arn: str | None = None
    principalId: str | None = None

    def canonical_identity(self) -> str:
        """Retourne la cle normalisee utilisee dans IDENTITY_PROFILES."""
        if self.userName and self.userName.strip():
            return self.userName.strip().lower()
        if self.arn and self.arn.strip():
            return self.arn.split("/")[-1].strip().lower()
        return self.type.strip().lower()


class CloudTrailLog(BaseModel):
    """Socle minimal (8 champs) d'un evenement CloudTrail valide avant features.py."""

    model_config = ConfigDict(extra="ignore")

    eventID: str = Field(..., min_length=1)
    eventTime: datetime
    eventName: str = Field(..., min_length=1)
    eventSource: str = Field(..., min_length=1)
    awsRegion: str = Field(..., min_length=1)
    sourceIPAddress: str = Field(..., min_length=1)
    userIdentity: UserIdentity
    errorCode: str | None = None

    @field_validator("eventTime", mode="before")
    @classmethod
    def parse_event_time(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str):
            normalized = value.strip()
            if normalized.endswith("Z"):
                normalized = normalized[:-1] + "+00:00"
            dt = datetime.fromisoformat(normalized)
        else:
            raise ValueError("eventTime must be an ISO 8601 string or datetime")

        if dt.tzinfo is None:
            raise ValueError("eventTime must include a timezone (e.g. UTC 'Z')")
        return dt.astimezone(timezone.utc)

    @field_validator("errorCode", mode="before")
    @classmethod
    def normalize_error_code(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text if text else None

    def canonical_identity(self) -> str:
        return self.userIdentity.canonical_identity()

    def missing_required_fields(self) -> list[str]:
        payload = self.model_dump()
        return [
            field
            for field in REQUIRED_LOG_FIELDS
            if field != "errorCode" and payload.get(field) in (None, "")
        ]


class FeatureWindowRecord(BaseModel):
    """Contrat d'une ligne agregee par (identity, window_start) pour le ML et l'API."""

    model_config = ConfigDict(extra="forbid")

    identity: str = Field(..., min_length=1)
    window_start: datetime
    event_count: int = Field(..., ge=0)
    sensitive_action_count: int = Field(..., ge=0)
    recon_action_count: int = Field(..., ge=0)
    error_count: int = Field(..., ge=0)
    access_denied_count: int = Field(..., ge=0)
    access_denied_ratio: float = Field(..., ge=0.0, le=1.0)
    unique_ips_count: int = Field(..., ge=0)
    new_ip_flag: int = Field(..., ge=0, le=1)
    off_hours_ratio: float = Field(..., ge=0.0, le=1.0)
    volume_ratio_to_baseline: float = Field(..., ge=0.0)

    def to_feature_dict(self) -> dict[str, float | int]:
        data = self.model_dump()
        return {col: data[col] for col in FEATURE_COLUMNS}


class LabelRecord(BaseModel):
    """Verite terrain stockee hors logs bruts (labels.csv / evaluation)."""

    model_config = ConfigDict(extra="forbid")

    identity: str = Field(..., min_length=1)
    window_start: datetime
    label: ScenarioLabel

    @field_validator("label")
    @classmethod
    def check_known_label(cls, value: str) -> str:
        if value not in SCENARIO_LABELS:
            raise ValueError(f"Unknown label '{value}', expected one of {SCENARIO_LABELS}")
        return value