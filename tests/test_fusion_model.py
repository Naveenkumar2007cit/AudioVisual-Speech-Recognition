"""Unit tests for AudioVisualFusion model."""

import json

import pytest
import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

from src.models.audio_encoder import AudioEncoder
from src.models.fusion_model import AudioVisualFusion, align_temporal_sequences
from src.models.visual_encoder import CTC_VOCAB, VisualEncoder, text_to_ctc_targets


def _build_tiny_fusion_model(tmp_path, fusion_type: str = "concat") -> AudioVisualFusion:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5, "b": 6}
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_file), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
    fe = Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False
    )
    processor = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tokenizer)
    config = Wav2Vec2Config(
        vocab_size=len(processor.tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
    )
    audio_enc = AudioEncoder.from_config(config, processor, device="cpu")
    visual_enc = VisualEncoder(gru_hidden_size=32, gru_layers=1)
    return AudioVisualFusion(audio_enc, visual_enc, fusion_dim=64, fusion_type=fusion_type)


def test_align_temporal_sequences():
    src = torch.rand(2, 25, 64)
    aligned = align_temporal_sequences(src, target_length=49)
    assert aligned.shape == (2, 49, 64)


@pytest.mark.parametrize("fusion_type", ["concat", "cross_attention"])
def test_fusion_modes_and_ctc_loss(tmp_path, fusion_type):
    model = _build_tiny_fusion_model(tmp_path, fusion_type=fusion_type)
    audio = torch.randn(2, 16000)  # 1s at 16 kHz
    lips = torch.rand(2, 25, 96, 96)  # 1s at 25 FPS

    # Audio-visual mode
    fused_av, logits_av = model(audio_waveforms=audio, lip_crops=lips, mode="audio_visual")
    assert fused_av.shape[0] == 2 and fused_av.shape[2] == 64
    assert logits_av.shape == (2, fused_av.shape[1], len(CTC_VOCAB))

    # Audio-only mode
    fused_a, logits_a = model(audio_waveforms=audio, mode="audio_only")
    assert fused_a.shape == fused_av.shape
    assert logits_a.shape == logits_av.shape

    # Visual-only mode
    fused_v, logits_v = model(lip_crops=lips, mode="visual_only")
    assert fused_v.shape == (2, 25, 64)
    assert logits_v.shape == (2, 25, len(CTC_VOCAB))

    # CTC loss calculation
    log_probs = logits_av.log_softmax(dim=-1).permute(1, 0, 2)
    targets = torch.cat([text_to_ctc_targets("bin"), text_to_ctc_targets("blue")])
    input_lengths = torch.full((2,), logits_av.shape[1], dtype=torch.long)
    target_lengths = torch.tensor([3, 4], dtype=torch.long)
    loss = nn.CTCLoss(blank=0, zero_infinity=True)(log_probs, targets, input_lengths, target_lengths)
    assert torch.isfinite(loss)


def test_fusion_transcribe_and_validation(tmp_path):
    model = _build_tiny_fusion_model(tmp_path)
    audio = torch.randn(1, 16000)
    lips = torch.rand(1, 25, 96, 96)

    texts = model.transcribe(audio_waveforms=audio, lip_crops=lips, mode="audio_visual")
    assert isinstance(texts, list) and len(texts) == 1 and isinstance(texts[0], str)

    with pytest.raises(ValueError):
        model(audio_waveforms=audio, lip_crops=None, mode="audio_visual")

    with pytest.raises(ValueError):
        model(audio_waveforms=None, mode="audio_only")

    with pytest.raises(ValueError):
        model(lip_crops=None, mode="visual_only")
