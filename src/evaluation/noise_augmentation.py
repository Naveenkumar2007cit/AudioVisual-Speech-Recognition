"""Reproducible SNR-controlled audio noise augmentation."""

from typing import Optional

import numpy as np

from config.settings import RANDOM_SEED

NOISE_CONDITIONS_DB = [None, 20.0, 10.0, 0.0, -5.0]  # None = Clean audio


def compute_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Compute actual Signal-to-Noise Ratio (dB) between clean and noisy signals."""
    noise = noisy - clean
    p_signal = float(np.mean(clean.astype(np.float64) ** 2))
    p_noise = float(np.mean(noise.astype(np.float64) ** 2))
    if p_noise <= 1e-12:
        return float("inf")
    return 10.0 * np.log10(p_signal / p_noise)


def add_noise_at_snr(
    waveform: np.ndarray,
    snr_db: Optional[float],
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Add reproducible Gaussian white noise to `waveform` at target `snr_db`.

    If `snr_db` is None, returns a copy of the clean waveform unchanged.
    """
    if snr_db is None:
        return waveform.astype(np.float32).copy()

    if waveform.size == 0:
        raise ValueError("Cannot add noise to an empty waveform.")

    rng = np.random.default_rng(seed)
    signal_power = float(np.mean(waveform.astype(np.float64) ** 2))
    if signal_power <= 1e-12:
        raise ValueError("Clean waveform has zero power; cannot scale noise to target SNR.")

    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(loc=0.0, scale=np.sqrt(target_noise_power), size=waveform.shape)
    noisy = waveform.astype(np.float64) + noise
    return noisy.astype(np.float32)
