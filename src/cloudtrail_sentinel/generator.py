from __future__ import annotations

import csv
import json
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import (
    IDENTITY_PROFILES,
    RECON_IAM_ACTIONS,
    SENSITIVE_IAM_ACTIONS,
    WINDOW_SIZE,
)
from .schemas import CloudTrailLog, LabelRecord, ScenarioLabel

NORMAL_READ_ACTIONS: tuple[str, ...] = (
    "GetUser",
    "ListAccessKeys",
    "GetRole",
    "GetPolicy",
)

PERSISTENCE_ACTIONS: tuple[str, ...] = (
    "CreateAccessKey",
    "CreateLoginProfile",
    "UpdateAssumeRolePolicy",
    "CreateUser",
)

ATTACK_IPS: tuple[str, ...] = (
    "185.220.101.42",
    "91.240.118.77",
    "45.155.205.99",
    "194.26.135.88",
)

WINDOW_MINUTES = int(WINDOW_SIZE.replace("min", ""))


def _window_start(ts: datetime) -> datetime:
    utc_ts = ts.astimezone(timezone.utc)
    floored_minute = (utc_ts.minute // WINDOW_MINUTES) * WINDOW_MINUTES
    return utc_ts.replace(minute=floored_minute, second=0, microsecond=0)


def _make_log(
    identity: str,
    event_time: datetime,
    event_name: str,
    source_ip: str,
    error_code: str | None = None,
    region: str = "eu-west-1",
) -> dict:
    profile = IDENTITY_PROFILES[identity]
    payload = {
        "eventID": str(uuid.uuid4()),
        "eventTime": event_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eventSource": "iam.amazonaws.com",
        "eventName": event_name,
        "awsRegion": region,
        "sourceIPAddress": source_ip,
        "userIdentity": {
            "type": "IAMUser",
            "userName": identity,
            "arn": f"arn:aws:iam::123456789012:user/{identity}",
        },
        "errorCode": error_code,
    }
    CloudTrailLog.model_validate(payload)
    return payload


def _allocate_unique_window(
    used_windows: set[tuple[str, datetime]],
    identity: str,
    candidate_start: datetime,
) -> datetime:
    """Garantit une cle (identity, window_start) unique pour eviter d'ecraser un label."""
    w_start = _window_start(candidate_start)
    while (identity, w_start) in used_windows:
        w_start += timedelta(minutes=WINDOW_MINUTES)
    used_windows.add((identity, w_start))
    return w_start


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_labels_csv(
    path: Path,
    window_labels: dict[tuple[str, datetime], ScenarioLabel],
    allowed_windows: set[tuple[str, datetime]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["identity", "window_start", "label"])
        writer.writeheader()
        for (identity, w_start), label in sorted(
            window_labels.items(), key=lambda kv: (kv[0][1], kv[0][0])
        ):
            if allowed_windows is not None and (identity, w_start) not in allowed_windows:
                continue
            record = LabelRecord(
                identity=identity,
                window_start=w_start,
                label=label,
            )
            writer.writerow(
                {
                    "identity": record.identity,
                    "window_start": record.window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "label": record.label,
                }
            )


def generate_dataset(
    output_dir: str | Path = "data",
    seed: int = 42,
    base_time: datetime | None = None,
    normal_windows_per_identity: int = 60,
    attack_windows_per_scenario: int = 20,
    sample_events_limit: int = 60,
) -> tuple[Path, Path]:
    """Genere raw/corpus.jsonl, annotated/labels.csv et un extrait dans samples/."""
    rng = random.Random(seed)
    out_path = Path(output_dir)

    start_dt = (
        base_time.astimezone(timezone.utc)
        if base_time is not None
        else datetime(2026, 12, 19, 8, 0, 0, tzinfo=timezone.utc)
    )

    logs: list[dict] = []
    window_labels: dict[tuple[str, datetime], ScenarioLabel] = {}
    used_windows: set[tuple[str, datetime]] = set()

    identities = list(IDENTITY_PROFILES.keys())

    # 1. Trafic NORMAL varie
    for idx_id, identity in enumerate(identities):
        profile = IDENTITY_PROFILES[identity]
        for w in range(normal_windows_per_identity):
            day_offset = w // 6
            slot_in_day = w % 6
            hour = (8 + slot_in_day * 3 + idx_id) % 24
            candidate = start_dt + timedelta(days=day_offset, hours=hour - start_dt.hour)
            w_start = _allocate_unique_window(used_windows, identity, candidate)
            window_labels[(identity, w_start)] = "NORMAL"

            jitter = rng.uniform(0.65, 1.15)
            count = max(1, int(profile.expected_events_per_window * jitter))
            for _ in range(count):
                ts = w_start + timedelta(seconds=rng.randint(0, WINDOW_MINUTES * 60 - 1))
                ip = rng.choice(profile.home_ips)
                action = rng.choice(NORMAL_READ_ACTIONS if w % 2 == 0 else RECON_IAM_ACTIONS[:2])
                error_code = "AccessDenied" if rng.random() < 0.05 else None
                logs.append(_make_log(identity, ts, action, ip, error_code, profile.home_region))

    # 2. Scenarios d'attaque multi-fenetres avec variantes
    scenarios: list[ScenarioLabel] = ["S1-A", "S1-B", "S1-C"]
    attack_cursor = start_dt + timedelta(days=12)

    for s_idx, scenario in enumerate(scenarios):
        for k in range(attack_windows_per_scenario):
            identity = identities[(k + s_idx) % len(identities)]
            profile = IDENTITY_PROFILES[identity]
            bad_ip = rng.choice(ATTACK_IPS)

            if scenario == "S1-A":
                candidate = attack_cursor + timedelta(minutes=(k * 20 + s_idx * 7))
                w_start = _allocate_unique_window(used_windows, identity, candidate)
                window_labels[(identity, w_start)] = "S1-A"

                ip_used = bad_ip if k % 4 != 0 else rng.choice(profile.home_ips)
                denied_n = rng.randint(3, 7)
                success_n = rng.randint(2, 5)
                for i in range(denied_n):
                    ts = w_start + timedelta(seconds=10 * i)
                    action = rng.choice(SENSITIVE_IAM_ACTIONS)
                    logs.append(_make_log(identity, ts, action, ip_used, "AccessDenied", profile.home_region))
                for i in range(success_n):
                    ts = w_start + timedelta(seconds=120 + 15 * i)
                    action = rng.choice(SENSITIVE_IAM_ACTIONS[:5])
                    logs.append(_make_log(identity, ts, action, ip_used, None, profile.home_region))

            elif scenario == "S1-B":
                night_hour = (1 + (k % 4)) if k % 5 != 0 else 22
                candidate = (attack_cursor + timedelta(days=k)).replace(
                    hour=night_hour, minute=(k * 10) % 60, second=0
                )
                w_start = _allocate_unique_window(used_windows, identity, candidate)
                window_labels[(identity, w_start)] = "S1-B"

                n_events = rng.randint(3, 7)
                for i in range(n_events):
                    ts = w_start + timedelta(seconds=35 * i)
                    action = PERSISTENCE_ACTIONS[(i + k) % len(PERSISTENCE_ACTIONS)]
                    err = "AccessDenied" if (k % 3 == 0 and i == 0) else None
                    logs.append(_make_log(identity, ts, action, bad_ip, err, profile.home_region))

            elif scenario == "S1-C":
                candidate = attack_cursor + timedelta(hours=2, minutes=(k * 30 + s_idx * 10))
                w_start = _allocate_unique_window(used_windows, identity, candidate)
                window_labels[(identity, w_start)] = "S1-C"

                burst_count = max(
                    int(profile.expected_events_per_window * rng.uniform(1.8, 3.2)),
                    18,
                )
                for i in range(burst_count):
                    ts = w_start + timedelta(seconds=(i * 12) % (WINDOW_MINUTES * 60 - 1))
                    action = RECON_IAM_ACTIONS[i % len(RECON_IAM_ACTIONS)]
                    err = "AccessDenied" if i % rng.choice([2, 3, 4]) == 0 else None
                    logs.append(_make_log(identity, ts, action, bad_ip, err, profile.home_region))

    logs.sort(key=lambda r: r["eventTime"])

    # Ecriture principale (raw + annotated)
    corpus_path = out_path / "raw" / "corpus.jsonl"
    labels_path = out_path / "annotated" / "labels.csv"
    _write_jsonl(corpus_path, logs)
    _write_labels_csv(labels_path, window_labels)

    # Extrait coherent pour data/samples (logs + fenetres correspondantes)
    sample_logs = logs[:sample_events_limit]
    sample_windows: set[tuple[str, datetime]] = set()
    for row in sample_logs:
        identity = row["userIdentity"]["userName"]
        ts = datetime.fromisoformat(row["eventTime"].replace("Z", "+00:00"))
        sample_windows.add((identity, _window_start(ts)))

    _write_jsonl(out_path / "samples" / "corpus_sample.jsonl", sample_logs)
    _write_labels_csv(
        out_path / "samples" / "labels_sample.csv",
        window_labels,
        allowed_windows=sample_windows,
    )

    return corpus_path, labels_path