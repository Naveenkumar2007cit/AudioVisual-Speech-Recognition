"""Evaluation runner and dataset/checkpoint readiness audit."""

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.evaluation.metrics import summarize_evaluation
from src.evaluation.noise_augmentation import NOISE_CONDITIONS_DB, add_noise_at_snr


def audit_readiness(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    visual_ckpt: Optional[Path] = None,
    fusion_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    """Check whether GRID dataset files and trained checkpoints exist."""
    raw_files = list(raw_dir.rglob("*")) if raw_dir.exists() else []
    processed_files = list(processed_dir.rglob("*")) if processed_dir.exists() else []
    return {
        "raw_data_present": any(f.is_file() for f in raw_files),
        "processed_data_present": any(f.is_file() for f in processed_files),
        "visual_checkpoint_present": bool(visual_ckpt and visual_ckpt.exists()),
        "fusion_checkpoint_present": bool(fusion_ckpt and fusion_ckpt.exists()),
    }


def evaluate_samples(
    samples: Sequence[Tuple[np.ndarray, Optional[np.ndarray], str]],
    predict_fn: Callable[[np.ndarray, Optional[np.ndarray]], str],
    mode: str,
    checkpoint_id: str,
    dataset_split: str,
    noise_conditions: Sequence[Optional[float]] = NOISE_CONDITIONS_DB,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run genuine evaluation across noise conditions on (waveform, lip_crops, ref_text) samples."""
    if not samples:
        raise ValueError("No evaluation samples provided.")

    results: List[Dict[str, Any]] = []
    for snr_db in noise_conditions:
        refs: List[str] = []
        hyps: List[str] = []
        times: List[float] = []
        label = "clean" if snr_db is None else f"{snr_db:g} dB"

        for idx, (waveform, lips, ref_text) in enumerate(samples):
            noisy_audio = add_noise_at_snr(waveform, snr_db=snr_db, seed=seed + idx)
            t0 = time.perf_counter()
            hyp = predict_fn(noisy_audio, lips)
            dt = time.perf_counter() - t0
            refs.append(ref_text)
            hyps.append(hyp)
            times.append(dt)

        metrics = summarize_evaluation(refs, hyps, times)
        results.append(
            {
                "mode": mode,
                "checkpoint": checkpoint_id,
                "split": dataset_split,
                "noise_condition": label,
                **metrics,
            }
        )
    return results
