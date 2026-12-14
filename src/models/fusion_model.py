"""Multimodal Audio-Visual Fusion model with CTC output head."""

from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.audio_encoder import AudioEncoder
from src.models.visual_encoder import CTC_VOCAB, VisualEncoder, ctc_greedy_decode

FusionType = Literal["concat", "cross_attention"]
InferenceMode = Literal["audio_visual", "audio_only", "visual_only"]


def align_temporal_sequences(
    source: torch.Tensor,
    target_length: int,
) -> torch.Tensor:
    """Resample `source` of shape (B, T_src, D) to (B, target_length, D) via linear interpolation."""
    if source.shape[1] == target_length:
        return source
    # F.interpolate expects (B, C, T)
    x = source.permute(0, 2, 1)
    aligned = F.interpolate(x, size=target_length, mode="linear", align_corners=False)
    return aligned.permute(0, 2, 1)


class AudioVisualFusion(nn.Module):
    """Combines AudioEncoder and VisualEncoder features for CTC speech recognition."""

    def __init__(
        self,
        audio_encoder: AudioEncoder,
        visual_encoder: VisualEncoder,
        fusion_dim: int = 256,
        fusion_type: FusionType = "concat",
        vocab_size: int = len(CTC_VOCAB),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.audio_encoder = audio_encoder
        self.visual_encoder = visual_encoder
        self.fusion_dim = fusion_dim
        self.fusion_type = fusion_type
        self.vocab_size = vocab_size

        self.audio_proj = nn.Sequential(
            nn.Linear(audio_encoder.hidden_size, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_encoder.output_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        if fusion_type == "concat":
            self.fusion_layer = nn.Sequential(
                nn.Linear(fusion_dim * 2, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        elif fusion_type == "cross_attention":
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=fusion_dim, num_heads=4, dropout=dropout, batch_first=True
            )
            self.attn_norm = nn.LayerNorm(fusion_dim)
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")

        self.ctc_head = nn.Linear(fusion_dim, vocab_size)

    def forward(
        self,
        audio_waveforms: Optional[torch.Tensor] = None,
        lip_crops: Optional[torch.Tensor] = None,
        mode: InferenceMode = "audio_visual",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass supporting 'audio_visual', 'audio_only', and 'visual_only' modes.

        Returns:
            (fused_features, ctc_logits) with shapes (B, T, fusion_dim) and (B, T, vocab_size).
        """
        if mode == "audio_only":
            if audio_waveforms is None:
                raise ValueError("audio_waveforms is required for audio_only mode.")
            a_feat, _ = self.audio_encoder(audio_waveforms)
            fused = self.audio_proj(a_feat)
            return fused, self.ctc_head(fused)

        if mode == "visual_only":
            if lip_crops is None:
                raise ValueError("lip_crops is required for visual_only mode.")
            v_feat, _ = self.visual_encoder(lip_crops)
            fused = self.visual_proj(v_feat)
            return fused, self.ctc_head(fused)

        if mode == "audio_visual":
            if audio_waveforms is None or lip_crops is None:
                raise ValueError("Both audio_waveforms and lip_crops are required for audio_visual mode.")
            a_feat, _ = self.audio_encoder(audio_waveforms)
            v_feat, _ = self.visual_encoder(lip_crops)

            a_proj = self.audio_proj(a_feat)  # (B, T_a, fusion_dim)
            v_proj = self.visual_proj(v_feat)  # (B, T_v, fusion_dim)

            # Align visual sequence (25 Hz) to audio sequence (50 Hz)
            v_aligned = align_temporal_sequences(v_proj, target_length=a_proj.shape[1])

            if self.fusion_type == "concat":
                fused = self.fusion_layer(torch.cat([a_proj, v_aligned], dim=-1))
            else:
                attn_out, _ = self.cross_attn(query=a_proj, key=v_aligned, value=v_aligned)
                fused = self.attn_norm(a_proj + attn_out)

            return fused, self.ctc_head(fused)

        raise ValueError(f"Unsupported mode: {mode}")

    @torch.inference_mode()
    def transcribe(
        self,
        audio_waveforms: Optional[torch.Tensor] = None,
        lip_crops: Optional[torch.Tensor] = None,
        mode: InferenceMode = "audio_visual",
    ) -> list[str]:
        """Run inference and return greedy-decoded CTC strings for a batch."""
        self.eval()
        _, logits = self.forward(audio_waveforms=audio_waveforms, lip_crops=lip_crops, mode=mode)
        return ctc_greedy_decode(logits)
