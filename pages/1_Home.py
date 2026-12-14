"""Page 1: Home Dashboard."""

import streamlit as st

from src.utils.file_handler import get_system_status

st.title("🏠 Home Dashboard")

st.markdown(
    """
### Project Overview
**Title:** Enhancing Speech Recognition Through Audio and Visual Fusion  
**Problem Statement:** Traditional audio-only speech recognition degrades significantly in noisy environments
(traffic, crowds, machinery, overlapping speakers).  
**Proposed Solution:** Fuse acoustic features (**Wav2Vec2**) with visual lip-movement features
(**3D-CNN + BiGRU**) using temporal alignment and multimodal fusion, decoded via **CTC**.
"""
)

st.markdown("### System Workflow")
st.code(
    "Audio Input (16 kHz) + Video Input (25 FPS)\n"
    "   ├── AudioEncoder (Wav2Vec2) ──────────┐\n"
    "   └── Lip Extraction -> VisualEncoder ──┴──> Temporal Alignment -> Fusion -> CTC Decoder -> Text",
    language="text",
)

st.markdown("### Technology Stack")
col1, col2, col3 = st.columns(3)
col1.info("**Deep Learning:** PyTorch, Hugging Face Transformers")
col2.info("**Audio & Vision:** Librosa, OpenCV, MediaPipe")
col3.info("**Evaluation & UI:** jiwer, Matplotlib, Streamlit")

st.markdown("### Honest System & Checkpoint Status")
status = get_system_status()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Audio Baseline", "Pretrained", "Hugging Face")
c2.metric("Visual Model", "Trained" if status["visual_checkpoint_present"] else "Training Pending")
c3.metric("Fusion Model", "Trained" if status["fusion_checkpoint_present"] else "Training Pending")
c4.metric("GRID Corpus", "Available" if status["raw_data_present"] else "Not Downloaded")
