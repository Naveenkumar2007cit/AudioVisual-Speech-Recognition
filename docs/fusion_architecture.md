# Audio-Visual Fusion Architecture (`AudioVisualFusion`)

## 1. Overview
`AudioVisualFusion` (`src/models/fusion_model.py`) combines acoustic features from `AudioEncoder` (Wav2Vec2) and lip-movement features from `VisualEncoder` (3D-CNN + BiGRU) to produce character-level CTC logits.

## 2. Branch Feature Dimensions
- **Audio Branch (`AudioEncoder`):**
  - Input: 16 kHz mono waveform `(B, N_samples)`
  - Output hidden states: `(B, T_a, D_a)` (~50 Hz, `D_a = 768` for `wav2vec2-base-960h`)
  - Projected to `(B, T_a, 256)` via `audio_proj` (`Linear -> LayerNorm -> ReLU -> Dropout`)
- **Visual Branch (`VisualEncoder`):**
  - Input: 25 FPS grayscale lip crops `(B, T_v, 96, 96)`
  - Output features: `(B, T_v, D_v)` (25 Hz, `D_v = 512` for default `gru_hidden_size=256`)
  - Projected to `(B, T_v, 256)` via `visual_proj` (`Linear -> LayerNorm -> ReLU -> Dropout`)

## 3. Temporal Alignment
Audio features (~50 Hz) and visual features (25 Hz) have different frame rates (`T_a != T_v`).
- `align_temporal_sequences()` uses 1D linear interpolation (`torch.nn.functional.interpolate`) to resample the visual sequence from `T_v` to `T_a`, preserving the finer 50 Hz temporal resolution for CTC character alignment.
- **Limitation:** Linear interpolation assumes uniform frame spacing and does not correct for large audio-video offset/drift; `synchronize_audio_video()` in `src/preprocessing/synchronization.py` must be run first.

## 4. Fusion Methods
1. **Concatenation (`fusion_type="concat"`):** Concatenates `(B, T_a, 256)` and `(B, T_a, 256)` along the feature dimension to `(B, T_a, 512)` and projects back to `(B, T_a, 256)`.
2. **Cross-Attention (`fusion_type="cross_attention"`):** Uses `nn.MultiheadAttention` with audio features as queries and aligned visual features as keys/values, followed by residual addition and `LayerNorm`.

## 5. CTC Decoding & Modes
- Output logits have shape `(B, T, 28)` using `CTC_VOCAB` (`<blank>`, space, `a`–`z`).
- Supports three inference modes: `audio_only`, `visual_only`, and `audio_visual`.
- **Limitation:** The fusion projection, visual encoder, and CTC head require training on an audio-visual dataset (e.g., GRID Corpus) before producing accurate transcriptions.
