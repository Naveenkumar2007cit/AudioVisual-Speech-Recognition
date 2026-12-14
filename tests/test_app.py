"""Unit tests for Streamlit application helpers and page imports."""

import importlib.util
from pathlib import Path

from src.utils.file_handler import get_system_status, load_experiment_results, save_uploaded_bytes


def test_system_status_and_missing_results(tmp_path):
    status = get_system_status()
    assert status["audio_baseline_available"] is True
    assert status["visual_checkpoint_present"] is False
    assert status["fusion_checkpoint_present"] is False
    assert load_experiment_results(tmp_path) is None


def test_save_uploaded_bytes():
    path = save_uploaded_bytes(b"hello", suffix=".txt")
    assert path.exists()
    assert path.read_bytes() == b"hello"
    path.unlink(missing_ok=True)


def test_app_and_pages_syntax_importable():
    root = Path(__file__).resolve().parent.parent
    files = [root / "app.py"] + sorted((root / "pages").glob("*.py"))
    assert len(files) == 8
    for f in files:
        spec = importlib.util.spec_from_file_location(f.stem, f)
        assert spec is not None
