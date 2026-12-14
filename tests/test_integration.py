"""End-to-end integration tests for preprocessing, models, checkpoints, and upload security."""

import json

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

from src.models.audio_encoder import AudioEncoder
from src.models.fusion_model import AudioVisualFusion
from src.models.visual_encoder import VisualEncoder
from src.preprocessing.audio_processor import load_and_preprocess_audio
from src.preprocessing.synchronization import synchronize_audio_video
from src.preprocessing.video_processor import extract_lip_regions, extract_video_frames
from src.utils.file_handler import (
    MAX_UPLOAD_BYTES,
    FileUploadError,
    cleanup_temp_file,
    save_uploaded_bytes,
)


def test_upload_security_validation():
    with pytest.raises(FileUploadError):
        save_uploaded_bytes(b"", ".wav")

    with pytest.raises(FileUploadError):
        save_uploaded_bytes(b"abc", ".exe")

    oversized = b"x" * (MAX_UPLOAD_BYTES + 1)
    with pytest.raises(FileUploadError):
        save_uploaded_bytes(oversized, ".wav")

    valid_path = save_uploaded_bytes(b"hello", ".wav")
    assert valid_path.exists()
    cleanup_temp_file(valid_path)
    assert not valid_path.exists()


def test_end_to_end_preprocessing_to_fusion_and_checkpoint_roundtrip(tmp_path):
    # 1. Create synthetic 1s audio & 1s video
    wav_path = tmp_path / "test.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sf.write(wav_path, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)

    vid_path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 120))
    for _ in range(25):
        writer.write(np.full((120, 160, 3), 120, dtype=np.uint8))
    writer.release()

    # 2. Preprocess & synchronize
    waveform, out_sr = load_and_preprocess_audio(wav_path)
    frames, fps = extract_video_frames(vid_path)
    lips = extract_lip_regions(frames)
    aligned_a, aligned_v = synchronize_audio_video(waveform, lips, audio_sr=out_sr, video_fps=int(fps))

    # 3. Build tiny fusion model & run forward
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5, "b": 6}
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_file), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True)
    processor = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tokenizer)
    cfg = Wav2Vec2Config(vocab_size=len(processor.tokenizer), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)

    audio_enc = AudioEncoder.from_config(cfg, processor, device="cpu")
    visual_enc = VisualEncoder(gru_hidden_size=32, gru_layers=1)
    fusion = AudioVisualFusion(audio_enc, visual_enc, fusion_dim=64, fusion_type="concat")

    a_tensor = torch.from_numpy(aligned_a).unsqueeze(0)
    v_tensor = torch.from_numpy(aligned_v).unsqueeze(0)
    _, logits = fusion(audio_waveforms=a_tensor, lip_crops=v_tensor, mode="audio_visual")
    assert logits.ndim == 3

    # 4. Checkpoint save & load round-trip
    ckpt_path = tmp_path / "fusion.pt"
    torch.save(fusion.state_dict(), ckpt_path)
    loaded_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    fusion.load_state_dict(loaded_state)
