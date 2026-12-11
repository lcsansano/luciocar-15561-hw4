"""The upload helper must never publish raw ticket data or course material."""

from pathlib import Path

import pytest

from tools.upload_to_github import ignore_patterns, is_ignored

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ignore_patterns(ROOT)


@pytest.mark.parametrize("rel", [
    "data/raw/party_tickets_anonymized_with_weather.csv",
    "data/raw/anything_else.txt",
    "input/MIT 15.561 Syllabus F2026.pdf",
    "pictures/original_party_photo.jpg",
    "notes/decision_log.md",
    "CLAUDE.md",
    ".venv/bin/python",
    "src/__pycache__/x.cpython-313.pyc",
    ".env",
    "some_export.xlsx",
    "stray.csv",
])
def test_private_paths_are_ignored(rel):
    """Private or junk paths are skipped.

    Args:
        rel (str): Path relative to the project root.

    Returns:
        None.
    """
    assert is_ignored(rel, PATTERNS)


@pytest.mark.parametrize("rel", [
    "data/processed/tickets_clean.csv",
    "results/tables/metrics.csv",
    "src/features.py",
    "docs/index.html",
    "docs/img/night-1.jpg",
    "README.md",
    "run_all.py",
])
def test_public_paths_are_uploaded(rel):
    """Code, anonymized data and outputs are uploaded.

    Args:
        rel (str): Path relative to the project root.

    Returns:
        None.
    """
    assert not is_ignored(rel, PATTERNS)


def test_never_upload_beats_negation():
    """A "!" rule cannot re-include the raw data folder.

    Returns:
        None.
    """
    assert is_ignored("data/raw/x.csv", ["*.csv", "!data/raw/*.csv"])
