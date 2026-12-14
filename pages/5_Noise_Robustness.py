"""Page 5: Noise Robustness Testing."""

import io

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from src.evaluation.noise_augmentation import add_noise_at_snr, compute_snr_db
from src.preprocessing.audio_processor import AudioValidationError, load_and_preprocess_audio
from src.utils.file_handler import save_uploaded_bytes

st.title("🔊 Noise Robustness Testing")
st.caption("Apply controlled Gaussian noise at 20, 10, 0, and -5 dB SNR and inspect the waveform.")

uploaded = st.file_uploader("Upload clean audio (WAV, FLAC)", type=["wav", "flac"])
snr_choice = st.select_slider("Target SNR (dB)", options=[20, 10, 0, -5], value=10)

if uploaded is not None:
    tmp_path = save_uploaded_bytes(uploaded.getvalue(), suffix=f".{uploaded.name.split('.')[-1]}")
    try:
        clean, sr = load_and_preprocess_audio(tmp_path)
        noisy = add_noise_at_snr(clean, snr_db=float(snr_choice), seed=42)
        actual_snr = compute_snr_db(clean, noisy)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Clean Audio")
            st.audio(uploaded)
        with c2:
            st.subheader(f"Noisy Audio (Target: {snr_choice} dB | Actual: {actual_snr:.2f} dB)")
            buf = io.BytesIO()
            sf.write(buf, noisy, sr, format="WAV")
            st.audio(buf.getvalue(), format="audio/wav")

        fig, ax = plt.subplots(figsize=(9, 3))
        t = np.linspace(0, len(clean) / sr, len(clean))
        ax.plot(t, noisy, alpha=0.6, label=f"Noisy ({snr_choice} dB)", linewidth=0.5)
        ax.plot(t, clean, alpha=0.85, label="Clean", linewidth=0.6)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Clean vs. Noisy Waveform Comparison")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    except AudioValidationError as exc:
        st.error(f"Audio validation failed: {exc}")
    except Exception as exc:
        st.error(f"Error: {exc}")
