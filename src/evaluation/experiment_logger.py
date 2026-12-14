"""Experiment logging (CSV, JSON, and comparison plots) for AudioVision AI."""

import json
from pathlib import Path
from typing import Any, Dict, List, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config.settings import EXPERIMENTS_DIR


def save_results_csv(records: List[Dict[str, Any]], output_path: Union[str, Path]) -> Path:
    """Save experiment result records to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    return path


def save_results_json(summary: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Save experiment summary dictionary to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def plot_metric_by_noise(
    records: List[Dict[str, Any]],
    metric: str,
    output_path: Union[str, Path],
    title: str,
) -> Path:
    """Generate a line plot of `metric` ('wer' or 'cer') vs noise_condition per model mode."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, group in df.groupby("mode"):
        ax.plot(group["noise_condition"].astype(str), group[metric], marker="o", label=mode)

    ax.set_xlabel("Noise Condition")
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
