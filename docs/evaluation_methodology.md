# Evaluation Methodology & Noise Robustness

## 1. Dataset & Split
- **Target Dataset:** GRID Corpus (25 FPS video, 16 kHz resampled audio, `.align` word transcripts).
- **Splitting:** Deterministic `70% / 15% / 15%` (`train / val / test`) via `split_dataset()` with `RANDOM_SEED = 42` to prevent utterance or speaker leakage.

## 2. Evaluation Metrics (`src/evaluation/metrics.py`)
- **Text Normalization:** Lowercase, strip punctuation, collapse whitespace (`normalize_text()`).
- **Word Error Rate (WER):** $\text{WER} = \frac{S + D + I}{N}$ computed via `jiwer.wer()`.
- **Character Error Rate (CER):** $\text{CER} = \frac{S_c + D_c + I_c}{N_c}$ computed via `jiwer.cer()`.
- **Inference Time:** Measured per utterance with `time.perf_counter()` and averaged.

## 3. Noise Augmentation (`src/evaluation/noise_augmentation.py`)
- **Conditions:** `Clean`, `20 dB`, `10 dB`, `0 dB`, and `-5 dB` SNR.
- **Method:** Reproducible Gaussian white noise scaled to target SNR:
  $$P_{\text{noise}} = \frac{P_{\text{signal}}}{10^{\text{SNR}_{\text{dB}} / 10}}$$
- Video frames are **never** altered during audio noise robustness testing.

## 4. Model Comparison & Checkpoint Requirements
- **Audio-Only (`facebook/wav2vec2-base-960h`):** Pretrained English ASR baseline; note that GRID uses a constrained 6-word command vocabulary.
- **Visual-Only (`VisualEncoder`):** Requires trained weights on GRID lip crops before evaluation.
- **Audio-Visual (`AudioVisualFusion`):** Requires trained fusion + visual weights before evaluation.

## 5. Limitations
- Until GRID Corpus is downloaded/preprocessed and `VisualEncoder` / `AudioVisualFusion` are trained on Google Colab, full 3-way dataset evaluation is **BLOCKED**.
