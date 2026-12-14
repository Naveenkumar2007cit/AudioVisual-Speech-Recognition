"""Unit tests for VisualEncoder, CTC loss, and greedy decoding."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.visual_encoder import (
    CTC_VOCAB,
    VisualEncoder,
    ctc_greedy_decode,
    text_to_ctc_targets,
)


def test_visual_encoder_forward_shapes():
    model = VisualEncoder(gru_hidden_size=64, gru_layers=1)
    x = torch.rand(2, 15, 96, 96)  # (B=2, T=15, H=96, W=96)
    features, logits = model(x)
    assert features.shape == (2, 15, 128)
    assert logits.shape == (2, 15, len(CTC_VOCAB))


def test_visual_encoder_ctc_loss_and_decode():
    model = VisualEncoder(gru_hidden_size=64, gru_layers=1)
    x = torch.rand(1, 20, 96, 96)
    _, logits = model(x)

    log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # (T, B, V)
    target = text_to_ctc_targets("bin blue")
    input_lengths = torch.tensor([20], dtype=torch.long)
    target_lengths = torch.tensor([len(target)], dtype=torch.long)

    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    loss = ctc_loss(log_probs, target, input_lengths, target_lengths)
    assert torch.isfinite(loss)

    decoded = ctc_greedy_decode(logits)
    assert len(decoded) == 1
    assert isinstance(decoded[0], str)


def test_visual_encoder_cpu_inference_and_validation():
    model = VisualEncoder(gru_hidden_size=64, gru_layers=1)
    lips = np.random.rand(10, 96, 96).astype(np.float32)
    text = model.transcribe(lips, device="cpu")
    assert isinstance(text, str)

    with pytest.raises(ValueError):
        model(torch.rand(1, 0, 96, 96))

    with pytest.raises(ValueError):
        model(torch.rand(96, 96))
