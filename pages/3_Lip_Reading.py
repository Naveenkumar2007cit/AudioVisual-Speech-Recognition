"""Page 3: Video & Lip-Reading Analysis."""

import streamlit as st

from src.preprocessing.video_processor import VideoValidationError, extract_lip_regions, extract_video_frames
from src.utils.file_handler import get_system_status, save_uploaded_bytes

st.title("👄 Lip Reading & Visual Analysis")

status = get_system_status()
if not status["visual_checkpoint_present"]:
    st.warning("Visual model training is pending. Lip-reading predictions are currently unavailable.")

uploaded_video = st.file_uploader("Upload a video file (MP4, AVI, MOV, MPG)", type=["mp4", "avi", "mov", "mpg"])
if uploaded_video is not None:
    st.video(uploaded_video)
    tmp_path = save_uploaded_bytes(uploaded_video.getvalue(), suffix=f".{uploaded_video.name.split('.')[-1]}")
    try:
        with st.spinner("Extracting 25 FPS frames and 96×96 lip regions..."):
            frames, fps = extract_video_frames(tmp_path)
            lips = extract_lip_regions(frames)
        st.success(f"Extracted {len(frames)} frames at {fps:.0f} FPS | Lip tensor shape: {lips.shape}")

        # Show up to 5 sample lip crops
        num_preview = min(5, len(lips))
        cols = st.columns(num_preview)
        indices = [int(i * (len(lips) - 1) / max(num_preview - 1, 1)) for i in range(num_preview)]
        for col, idx in zip(cols, indices):
            col.image(lips[idx], caption=f"Frame {idx}", clamp=True, width=96)
    except VideoValidationError as exc:
        st.error(f"Video validation failed: {exc}")
    except Exception as exc:
        st.error(f"Error processing video: {exc}")
