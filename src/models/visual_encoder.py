"""Visual speech encoder (3D-CNN + BiGRU + CTC) for lip-reading."""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

# Character-level CTC vocabulary: index 0 is reserved for CTC <blank>
CTC_VOCAB: List[str] = ["<blank>", " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
CHAR_TO_IDX = {ch: idx for idx, ch in enumerate(CTC_VOCAB)}
IDX_TO_CHAR = {idx: ch for idx, ch in enumerate(CTC_VOCAB)}


def text_to_ctc_targets(text: str) -> torch.Tensor:
    """Convert a lowercase string into a 1D tensor of CTC token indices."""
    indices = [CHAR_TO_IDX[ch] for ch in text.lower() if ch in CHAR_TO_IDX and ch != "<blank>"]
    return torch.tensor(indices, dtype=torch.long)


def ctc_greedy_decode(logits: torch.Tensor, blank_idx: int = 0) -> List[str]:
    """Greedy CTC decoding: argmax -> collapse repeats -> remove blanks."""
    pred_ids = torch.argmax(logits, dim=-1).detach().cpu().tolist()
    decoded: List[str] = []
    for seq in pred_ids:
        chars: List[str] = []
        prev = None
        for idx in seq:
            if idx != prev and idx != blank_idx:
                chars.append(IDX_TO_CHAR.get(idx, ""))
            prev = idx
        decoded.append("".join(chars).strip())
    return decoded


class VisualEncoder(nn.Module):
    """3D-CNN + BiGRU visual speech encoder with a CTC head.

    Input:
        (B, T, 96, 96) or (B, 1, T, 96, 96) float32 tensor in [0, 1].
    Outputs:
        features: (B, T, output_dim) temporal visual features for multimodal fusion.
        logits:   (B, T, vocab_size) CTC logits for visual-only recognition.
    """

    def __init__(
        self,
        vocab_size: int = len(CTC_VOCAB),
        cnn_channels: Tuple[int, int, int] = (32, 64, 96),
        gru_hidden_size: int = 256,
        gru_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        c1, c2, c3 = cnn_channels

        # 3D-CNN: downsample spatially (96 -> 48 -> 24 -> 12) while keeping T intact
        self.frontend3d = nn.Sequential(
            nn.Conv3d(1, c1, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.BatchNorm3d(c1),
            nn.ReLU(inplace=True),
            nn.Conv3d(c1, c2, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(c2),
            nn.ReLU(inplace=True),
            nn.Conv3d(c2, c3, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((None, 4, 4)),  # (B, c3, T, 4, 4)
        )

        flat_dim = c3 * 4 * 4
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, gru_hidden_size),
            nn.LayerNorm(gru_hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.gru = nn.GRU(
            input_size=gru_hidden_size,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.output_dim = gru_hidden_size * 2
        self.ctc_head = nn.Linear(self.output_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 4:
            # (B, T, H, W) -> (B, 1, T, H, W)
            x = x.unsqueeze(1)
        elif x.ndim != 5:
            raise ValueError(f"Expected 4D (B, T, H, W) or 5D (B, 1, T, H, W) tensor, got {x.ndim}D")

        if x.shape[2] == 0:
            raise ValueError("Input video sequence has 0 frames.")

        # (B, 1, T, 96, 96) -> (B, c3, T, 4, 4)
        feat = self.frontend3d(x)
        b, c, t, h, w = feat.shape
        # -> (B, T, c * h * w)
        feat = feat.permute(0, 2, 1, 3, 4).contiguous().view(b, t, c * h * w)
        feat = self.proj(feat)
        seq_out, _ = self.gru(feat)  # (B, T, output_dim)
        logits = self.ctc_head(seq_out)  # (B, T, vocab_size)
        return seq_out, logits

    @torch.inference_mode()
    def transcribe(
        self,
        lip_crops: Union[np.ndarray, torch.Tensor],
        device: Optional[str] = None,
    ) -> str:
        """Run visual-only inference on a single (T, 96, 96) lip-crop sequence."""
        self.eval()
        target_device = device or next(self.parameters()).device
        if isinstance(lip_crops, np.ndarray):
            tensor = torch.from_numpy(lip_crops).float()
        else:
            tensor = lip_crops.float()

        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)  # (1, T, H, W)
        tensor = tensor.to(target_device)
        _, logits = self.forward(tensor)
        return ctc_greedy_decode(logits)[0]
