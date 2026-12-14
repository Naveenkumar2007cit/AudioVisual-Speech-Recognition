"""Unit tests for AudioEncoder."""

import numpy as np
import torch
from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

from src.models.audio_encoder import AudioEncoder


def _make_tiny_processor(tmp_path) -> Wav2Vec2Processor:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5, "b": 6}
    vocab_file = tmp_path / "vocab.json"
    import json
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_file), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False
    )
    return Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def test_audio_encoder_forward_and_transcribe(tmp_path):
    processor = _make_tiny_processor(tmp_path)
    config = Wav2Vec2Config(
        vocab_size=len(processor.tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
    )
    encoder = AudioEncoder.from_config(config, processor, device="cpu")

    waveform = np.random.randn(16000).astype(np.float32)
    hidden, logits = encoder(torch.from_numpy(waveform).unsqueeze(0))
    assert hidden.ndim == 3 and hidden.shape[-1] == 32
    assert logits.ndim == 3 and logits.shape[-1] == len(processor.tokenizer)

    text = encoder.transcribe(waveform, sample_rate=16000)
    assert isinstance(text, str)
