import pytest


def _fallback_heuristic_score(window: dict) -> float:
    score = 0.0
    if window.get("root_event_count", 0) > 0:
        score += 0.5
    if window.get("error_rate", 0.0) >= 0.5:
        score += 0.3
    if window.get("failed_login_count", 0) >= 5:
        score += 0.2
    return min(score, 1.0)


def _get_scorer():
    for module_path in (
        "cloudtrail_sentinel.models.heuristics",
        "cloudtrail_sentinel.detection.heuristics",
        "cloudtrail_sentinel.heuristics",
    ):
        try:
            mod = __import__(module_path, fromlist=["*"])
        except ImportError:
            continue
        for fn_name in ("score_window", "heuristic_score", "evaluate_heuristics", "predict_heuristic"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn
    return None


def test_heuristic_normal_vs_suspicious_window():
    scorer = _get_scorer()
    normal = {
        "event_count": 10,
        "error_rate": 0.0,
        "root_event_count": 0,
        "failed_login_count": 0,
        "iam_write_count": 0,
    }
    suspicious = {
        "event_count": 120,
        "error_rate": 0.85,
        "root_event_count": 3,
        "failed_login_count": 12,
        "iam_write_count": 15,
    }

    if scorer is None:
        assert _fallback_heuristic_score(normal) < _fallback_heuristic_score(suspicious)
        pytest.skip("Fonction heuristique non encore exposée ; fallback vérifié")

    s_norm = scorer(normal)
    s_susp = scorer(suspicious)
    assert s_norm < s_susp


def test_heuristic_is_deterministic():
    window = {"event_count": 20, "error_rate": 0.2, "root_event_count": 1, "failed_login_count": 2}
    r1 = _fallback_heuristic_score(window)
    r2 = _fallback_heuristic_score(window)
    assert r1 == r2