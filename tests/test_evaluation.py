"""Unit tests for Phase 7 evaluation metrics, noise augmentation, and logging."""

import numpy as np
import pytest

from src.evaluation.evaluate import audit_readiness, evaluate_samples
from src.evaluation.experiment_logger import plot_metric_by_noise, save_results_csv, save_results_json
from src.evaluation.metrics import compute_cer, compute_wer, summarize_evaluation
from src.evaluation.noise_augmentation import add_noise_at_snr, compute_snr_db


def test_wer_and_cer_including_empty_prediction():
    assert compute_wer(["bin blue at f two now"], ["bin blue at f two now"]) == 0.0
    assert compute_cer(["bin"], ["bin"]) == 0.0
    assert compute_wer(["bin blue"], [""]) == 1.0
    assert compute_cer(["bin"], [""]) == 1.0

    with pytest.raises(ValueError):
        compute_wer([], [])


def test_noise_augmentation_snr_and_reproducibility():
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    clean = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    assert np.allclose(add_noise_at_snr(clean, None), clean)

    for target_snr in [20.0, 10.0, 0.0, -5.0]:
        noisy1 = add_noise_at_snr(clean, target_snr, seed=42)
        noisy2 = add_noise_at_snr(clean, target_snr, seed=42)
        assert np.allclose(noisy1, noisy2)
        actual_snr = compute_snr_db(clean, noisy1)
        assert actual_snr == pytest.approx(target_snr, abs=0.3)

    with pytest.raises(ValueError):
        add_noise_at_snr(np.array([], dtype=np.float32), 10.0)


def test_experiment_logger_and_evaluate_samples(tmp_path):
    clean = np.random.randn(8000).astype(np.float32)
    samples = [(clean, None, "bin blue")]
    records = evaluate_samples(
        samples=samples,
        predict_fn=lambda audio, lips: "bin blue",
        mode="audio_only",
        checkpoint_id="dummy-test",
        dataset_split="test",
        noise_conditions=[None, 10.0],
    )
    assert len(records) == 2
    assert records[0]["wer"] == 0.0
    assert records[0]["num_utterances"] == 1

    csv_path = save_results_csv(records, tmp_path / "res.csv")
    json_path = save_results_json({"records": records}, tmp_path / "res.json")
    plot_path = plot_metric_by_noise(records, "wer", tmp_path / "wer.png", "WER vs Noise")
    assert csv_path.exists() and json_path.exists() and plot_path.exists()

    readiness = audit_readiness()
    assert "raw_data_present" in readiness
