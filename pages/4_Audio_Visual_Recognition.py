"""Page 4: Audio-Visual Speech Recognition."""

import streamlit as st

from src.preprocessing.audio_processor import AudioValidationError, load_and_preprocess_audio
from src.preprocessing.synchronization import synchronize_audio_video
from src.preprocessing.video_processor import VideoValidationError, extract_lip_regions, extract_video_frames
from src.utils.file_handler import get_system_status, save_uploaded_bytes

st.title("🎬 Audio-Visual Recognition")

status = get_system_status()
if not status["fusion_checkpoint_present"]:
    st.warning(
        "Audio-Visual Fusion model training is pending. "
        "AVSR inference is currently unavailable until a trained checkpoint is provided."
    )

col1, col2 = st.columns(2)
with col1:
    audio_file = st.file_uploader("Upload synchronized audio (WAV, FLAC)", type=["wav", "flac"])
with col2:
    video_file = st.file_uploader("Upload synchronized video (MP4, AVI, MPG)", type=["mp4", "avi", "mpg"])

if audio_file is not None and video_file is not None:
    a_path = save_uploaded_bytes(audio_file.getvalue(), suffix=f".{audio_file.name.split('.')[-1]}")
    v_path = save_uploaded_bytes(video_file.getvalue(), suffix=f".{video_file.name.split('.')[-1]}")
    try:
        with st.spinner("Preprocessing and synchronizing audio & video..."):
            waveform, sr = load_and_preprocess_audio(a_path)
            frames, fps = extract_video_frames(v_path)
            lips = extract_lip_regions(frames)
            aligned_a, aligned_v = synchronize_audio_video(waveform, lips, audio_sr=sr, video_fps=int(fps))
        st.success(
            f"Synchronized! Audio samples: {len(aligned_a)} ({len(aligned_a)/sr:.2f}s) | "
            f"Lip frames: {len(aligned_v)} ({len(aligned_v)/fps:.2f}s)"
        )
    except (AudioValidationError, VideoValidationError) as exc:
        st.error(f"Validation error: {exc}")
    except Exception as exc:
        st.error(f"Processing error: {exc}")
