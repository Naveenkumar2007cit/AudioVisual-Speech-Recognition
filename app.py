"""AudioVision AI – Main Streamlit Application."""

import streamlit as st

from src.utils.file_handler import get_system_status

st.set_page_config(
    page_title="AudioVision AI – Audio-Visual Speech Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎙️ AudioVision AI – Audio-Visual Speech Recognition")
st.caption("Deep Learning PBL Project | Chennai Institute of Technology | Team: Naveen Kumar S & Ramsankar A")

st.markdown(
    """
Welcome to **AudioVision AI**. Use the sidebar navigation to explore:
1. **Home** – Project overview, architecture, and live system status.
2. **Audio Recognition** – Audio-only speech recognition using the pretrained Wav2Vec2 baseline.
3. **Lip Reading** – Video frame extraction, lip-region cropping, and visual-only status.
4. **Audio-Visual Recognition** – Synchronized audio + video preprocessing and fusion status.
5. **Noise Robustness** – Controlled SNR noise augmentation (20, 10, 0, -5 dB) and waveform comparison.
6. **Model Evaluation** – Genuine WER, CER, and noise-robustness results from `experiments/results/`.
7. **About Project** – Research gap, methodology, and references.
"""
)

status = get_system_status()
st.sidebar.markdown("### System Status")
st.sidebar.success("Audio Baseline: Pretrained (Hugging Face)")
st.sidebar.warning("Visual Model: Training Pending")
st.sidebar.warning("Fusion Model: Training Pending")
if status["raw_data_present"]:
    st.sidebar.success("GRID Corpus: Available")
else:
    st.sidebar.error("GRID Corpus: Not Downloaded")
