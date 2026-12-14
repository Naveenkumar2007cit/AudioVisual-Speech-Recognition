"""Evaluation metrics (WER, CER, inference timing) for AudioVision AI."""

import re
from typing import Dict, List, Sequence

import jiwer


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for fair WER/CER."""
    cleaned = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Compute corpus-level Word Error Rate using jiwer."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length.")
    if not references:
        raise ValueError("Cannot compute WER on empty sequences.")

    refs = [normalize_text(r) for r in references]
    hyps = [normalize_text(h) for h in hypotheses]
    return float(jiwer.wer(refs, hyps))


def compute_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Compute corpus-level Character Error Rate using jiwer."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length.")
    if not references:
        raise ValueError("Cannot compute CER on empty sequences.")

    refs = [normalize_text(r) for r in references]
    hyps = [normalize_text(h) for h in hypotheses]
    return float(jiwer.cer(refs, hyps))


def summarize_evaluation(
    references: Sequence[str],
    hypotheses: Sequence[str],
    inference_times_sec: Sequence[float],
) -> Dict[str, float]:
    """Compute WER, CER, sample count, and average inference time."""
    if not references:
        raise ValueError("No utterances provided for evaluation.")
    if len(inference_times_sec) != len(references):
        raise ValueError("inference_times_sec must match references length.")

    return {
        "num_utterances": int(len(references)),
        "wer": compute_wer(references, hypotheses),
        "cer": compute_cer(references, hypotheses),
        "avg_inference_time_sec": float(sum(inference_times_sec) / len(inference_times_sec)),
    }
