from pathlib import Path
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "data" / "samples"

EXPECTED_COLUMNS = {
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
}


def _sample_csv_files() -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(
        p for p in SAMPLES_DIR.glob("*.csv")
        if not p.name.startswith("labels")
    )


@pytest.mark.parametrize(
    "csv_path",
    _sample_csv_files(),
    ids=lambda p: p.name,
)
def test_sample_csv_exists_non_empty_and_has_expected_columns(csv_path: Path):
    assert csv_path.exists(), f"Fichier introuvable : {csv_path}"
    df = pd.read_csv(csv_path)
    assert len(df) > 0, f"{csv_path.name} est vide"

    missing = EXPECTED_COLUMNS - set(df.columns)
    assert not missing, f"Colonnes manquantes dans {csv_path.name} : {sorted(missing)}"


def test_samples_directory_has_at_least_one_csv():
    files = _sample_csv_files()
    assert len(files) >= 1, f"Aucun fichier CSV trouvé dans {SAMPLES_DIR}"


def test_labels_sample_exists_if_present():
    labels_path = SAMPLES_DIR / "labels_sample.csv"
    if labels_path.exists():
        df = pd.read_csv(labels_path)
        assert len(df) > 0