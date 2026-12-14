"""Page 2: Audio-Only Speech Recognition."""

import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.models.audio_encoder import AudioEncoder
from src.preprocessing.audio_processor import AudioValidationError, load_and_preprocess_audio
from src.utils.file_handler import save_uploaded_bytes

st.title("🎧 Audio-Only Recognition (Baseline)")
st.info(
    "Note: This page uses the pretrained **facebook/wav2vec2-base-960h** audio-only baseline, "
    "not the trained Audio-Visual Fusion model."
)


@st.cache_resource
def _load_audio_encoder() -> AudioEncoder:
    return AudioEncoder(model_name="facebook/wav2vec2-base-960h")


uploaded = st.file_uploader("Upload an audio file (WAV, FLAC, OGG)", type=["wav", "flac", "ogg"])
if uploaded is not None:
    st.audio(uploaded)
    tmp_path = save_uploaded_bytes(uploaded.getvalue(), suffix=f".{uploaded.name.split('.')[-1]}")
    try:
        waveform, sr = load_and_preprocess_audio(tmp_path)
        duration = len(waveform) / sr
        c1, c2 = st.columns(2)
        c1.metric("Sample Rate", f"{sr} Hz")
        c2.metric("Duration", f"{duration:.2f} s")

        fig, ax = plt.subplots(figsize=(8, 2.5))
        ax.plot(np.linspace(0, duration, len(waveform)), waveform, linewidth=0.6)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Preprocessed 16 kHz Normalized Waveform")
        st.pyplot(fig)
        plt.close(fig)

        if st.button("Run Audio-Only Recognition"):
            with st.spinner("Loading Wav2Vec2 baseline and transcribing..."):
                encoder = _load_audio_encoder()
                t0 = time.perf_counter()
                transcript = encoder.transcribe(waveform, sample_rate=sr)
                dt = time.perf_counter() - t0
            st.success(f"**Recognized Text:** {transcript or '(empty)'}")
            st.caption(f"Inference time: {dt:.3f} s")
    except AudioValidationError as exc:
        st.error(f"Audio validation failed: {exc}")
    except Exception as exc:
        st.error(f"Error processing audio: {exc}")
