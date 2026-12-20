from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_PATH = REPO_ROOT / "artifacts" / "audit_decisions.jsonl"


def append_audit_decision(
    payload: dict,
    result: dict,
    source_name: str = "api",
    audit_path: Path = DEFAULT_AUDIT_PATH,
) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    payload_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_name,
        "payload_sha256": payload_hash,
        "decision": result.get("decision") or result.get("label"),
        "risk_score": result.get("risk_score") or result.get("score"),
        "model_version": result.get("model_version", "unknown"),
    }
    with audit_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")