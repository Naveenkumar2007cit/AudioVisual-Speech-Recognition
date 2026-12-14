"""Audio-video synchronization, transcript parsing, and dataset splitting."""

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, TypeVar, Union

import numpy as np

from config.settings import (
    AUDIO_SAMPLE_RATE,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    VIDEO_FPS,
)

T = TypeVar("T")


def synchronize_audio_video(
    waveform: np.ndarray,
    video_frames: np.ndarray,
    audio_sr: int = AUDIO_SAMPLE_RATE,
    video_fps: int = VIDEO_FPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trim audio and video to the same duration so modalities stay aligned.

    Args:
        waveform: 1D audio array of shape (N_samples,).
        video_frames: Video array of shape (T_frames, ...).
        audio_sr: Audio sample rate in Hz.
        video_fps: Video frame rate in FPS.

    Returns:
        Tuple of (aligned_waveform, aligned_video_frames).
    """
    audio_dur = len(waveform) / float(audio_sr)
    video_dur = len(video_frames) / float(video_fps)
    min_dur = min(audio_dur, video_dur)

    target_samples = int(round(min_dur * audio_sr))
    target_frames = int(round(min_dur * video_fps))

    return waveform[:target_samples], video_frames[:target_frames]


def parse_grid_align_file(align_path: Union[str, Path]) -> str:
    """Parse a GRID Corpus .align file into a clean lowercase transcript."""
    path = Path(align_path)
    if not path.exists():
        raise FileNotFoundError(f"Align file not found: {path}")

    words: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 3:
            word = parts[2].lower()
            if word not in {"sil", "sp"}:
                words.append(word)
    return " ".join(words)


def split_dataset(
    items: Sequence[T],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[T]]:
    """Deterministically split items into train, val, and test sets without leakage."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    shuffled = list(items)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
