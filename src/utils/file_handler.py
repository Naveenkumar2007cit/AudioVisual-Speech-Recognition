"""Shared file handling, upload validation, checkpoint status, and experiment-loading utilities."""

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import EXPERIMENTS_DIR, PROJECT_ROOT
from src.evaluation.evaluate import audit_readiness

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety limit
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".mp4", ".avi", ".mov", ".mpg", ".txt"}


class FileUploadError(ValueError):
    """Raised when an uploaded file fails security or size validation."""


def save_uploaded_bytes(data: bytes, suffix: str) -> Path:
    """Validate and persist uploaded bytes to a temporary file."""
    if not data:
        raise FileUploadError("Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise FileUploadError(f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    clean_suffix = "." + re.sub(r"[^a-zA-Z0-9]", "", suffix.lstrip(".")).lower()
    if clean_suffix not in ALLOWED_SUFFIXES:
        raise FileUploadError(f"Unsupported file extension: {clean_suffix}")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=clean_suffix)
    try:
        tmp.write(data)
        tmp.flush()
    finally:
        tmp.close()
    return Path(tmp.name)


def cleanup_temp_file(path: Optional[Path]) -> None:
    """Safely remove a temporary file if it exists."""
    if path is not None and path.exists():
        try:
            os.unlink(path)
        except OSError:
            pass


def get_system_status() -> Dict[str, Any]:
    """Return honest availability status for datasets and model checkpoints."""
    visual_ckpt = CHECKPOINTS_DIR / "visual_encoder.pt"
    fusion_ckpt = CHECKPOINTS_DIR / "audio_visual_fusion.pt"
    status = audit_readiness(visual_ckpt=visual_ckpt, fusion_ckpt=fusion_ckpt)
    status["audio_baseline_available"] = True  # Pretrained Hugging Face Wav2Vec2
    status["visual_checkpoint_path"] = str(visual_ckpt)
    status["fusion_checkpoint_path"] = str(fusion_ckpt)
    return status


def load_experiment_results(results_dir: Path = EXPERIMENTS_DIR) -> Optional[pd.DataFrame]:
    """Load genuine CSV experiment results if any exist; otherwise return None."""
    if not results_dir.exists():
        return None
    csv_files = sorted(results_dir.glob("*.csv"))
    if not csv_files:
        return None
    frames: List[pd.DataFrame] = [pd.read_csv(f) for f in csv_files]
    return pd.concat(frames, ignore_index=True) if frames else None
