"""Audio preprocessing utilities for AudioVision AI."""

from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np

from config.settings import (
    AUDIO_SAMPLE_RATE,
    MAX_AUDIO_DURATION_SEC,
    MIN_AUDIO_DURATION_SEC,
)


class AudioValidationError(ValueError):
    """Raised when an audio file fails validation checks."""


def load_and_preprocess_audio(
    audio_path: Union[str, Path],
    target_sr: int = AUDIO_SAMPLE_RATE,
    normalize: bool = True,
    validate_duration: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load an audio file, resample to target_sr, validate duration, and normalize.

    Args:
        audio_path: Path to the audio file.
        target_sr: Target sample rate in Hz (default 16000).
        normalize: Whether to peak-normalize the waveform to [-1, 1].
        validate_duration: Whether to enforce min/max duration bounds.

    Returns:
        Tuple of (waveform_1d_float32, sample_rate).
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    waveform, sr = librosa.load(str(path), sr=target_sr, mono=True)
    if waveform.size == 0:
        raise AudioValidationError(f"Audio file is empty: {path}")

    duration = len(waveform) / sr
    if validate_duration:
        if duration < MIN_AUDIO_DURATION_SEC:
            raise AudioValidationError(
                f"Audio too short ({duration:.2f}s < {MIN_AUDIO_DURATION_SEC}s): {path}"
            )
        if duration > MAX_AUDIO_DURATION_SEC:
            raise AudioValidationError(
                f"Audio too long ({duration:.2f}s > {MAX_AUDIO_DURATION_SEC}s): {path}"
            )

    if normalize:
        peak = np.max(np.abs(waveform))
        if peak > 1e-8:
            waveform = waveform / peak

    return waveform.astype(np.float32), sr


def extract_log_mel_spectrogram(
    waveform: np.ndarray,
    sr: int = AUDIO_SAMPLE_RATE,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
) -> np.ndarray:
    """Compute log-mel spectrogram features (frames x n_mels)."""
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.T.astype(np.float32)
