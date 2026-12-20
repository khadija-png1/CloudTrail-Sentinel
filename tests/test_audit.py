import json
from pathlib import Path
from cloudtrail_sentinel.audit import append_audit_decision


def test_append_audit_decision_writes_valid_jsonl(tmp_path: Path):
    audit_file = tmp_path / "audit_decisions.jsonl"
    payload = {"identity": "alice", "features": {"root_event_count": 0}}
    result = {"decision": "NORMAL", "model_version": "rf+iso_v0.1.0"}

    append_audit_decision(
        payload=payload,
        result=result,
        source_name="api:/predict/windows",
        audit_path=audit_file,
    )

    lines = audit_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["source"] == "api:/predict/windows"
    assert record["decision"] == "NORMAL"
    assert len(record["payload_sha256"]) == 64
    assert "timestamp_utc" in record