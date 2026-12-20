import math
import pytest

EXPECTED_FEATURES = [
    "event_count",
    "unique_events",
    "error_rate",
    "iam_write_count",
    "root_event_count",
    "console_login_count",
    "failed_login_count",
    "distinct_ips",
    "distinct_users",
    "mean_inter_event_sec",
]


def _sample_window() -> dict:
    return {
        "event_count": 12,
        "unique_events": 5,
        "error_rate": 0.08,
        "iam_write_count": 1,
        "root_event_count": 0,
        "console_login_count": 1,
        "failed_login_count": 0,
        "distinct_ips": 1,
        "distinct_users": 1,
        "mean_inter_event_sec": 15.0,
    }


def test_sample_window_has_expected_features_and_finite_values():
    row = _sample_window()
    assert set(row.keys()) == set(EXPECTED_FEATURES)
    for key, value in row.items():
        assert isinstance(value, (int, float)), f"{key} doit être numérique"
        assert math.isfinite(value), f"{key} ne doit pas être NaN ou infini"


def test_pydantic_window_schema_if_present():
    schemas_mod = pytest.importorskip("cloudtrail_sentinel.api.schemas")
    schema_cls = getattr(schemas_mod, "WindowFeatures", None) or getattr(
        schemas_mod, "WindowInput", None
    )
    if schema_cls is None:
        pytest.skip("Aucun schéma WindowFeatures/WindowInput trouvé")

    obj = schema_cls(**_sample_window())
    assert obj is not None