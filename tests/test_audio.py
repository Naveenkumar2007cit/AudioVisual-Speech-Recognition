"""Unit tests for audio preprocessing."""

import numpy as np
import pytest
import soundfile as sf

from src.preprocessing.audio_processor import (
    AudioValidationError,
    extract_log_mel_spectrogram,
    load_and_preprocess_audio,
)


def test_load_and_preprocess_audio_resamples_and_normalizes(tmp_path):
    wav_path = tmp_path / "sample.wav"
    sr_orig = 22050
    t = np.linspace(0, 1.0, sr_orig, endpoint=False)
    signal = 0.25 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write(wav_path, signal, sr_orig)

    waveform, sr = load_and_preprocess_audio(wav_path, target_sr=16000)
    assert sr == 16000
    assert waveform.dtype == np.float32
    assert len(waveform) == pytest.approx(16000, abs=10)
    assert np.max(np.abs(waveform)) == pytest.approx(1.0, abs=1e-2)


def test_load_and_preprocess_audio_rejects_too_short(tmp_path):
    wav_path = tmp_path / "short.wav"
    signal = np.zeros(1600, dtype=np.float32)  # 0.1s at 16kHz
    sf.write(wav_path, signal, 16000)

    with pytest.raises(AudioValidationError):
        load_and_preprocess_audio(wav_path)


def test_extract_log_mel_spectrogram_shape():
    waveform = np.random.randn(16000).astype(np.float32)
    mel = extract_log_mel_spectrogram(waveform, sr=16000, n_mels=80)
    assert mel.ndim == 2
    assert mel.shape[1] == 80
