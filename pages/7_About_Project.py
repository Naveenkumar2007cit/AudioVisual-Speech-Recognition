"""Page 7: Project Information & References."""

import streamlit as st

st.title("ℹ️ About Project")

st.markdown(
    """
### Enhancing Speech Recognition Through Audio and Visual Fusion
**Institution:** Chennai Institute of Technology  
**Team Members:** Naveen Kumar S, Ramsankar A  
**Mentor:** Dr. P. Aurchana, M.TECH., Ph.D.

#### Research Gap
Audio-only ASR models (e.g., Wav2Vec2, Whisper) suffer sharp WER increases under low-SNR background noise.
Visual lip-movement cues are invariant to acoustic noise and provide complementary phonetic information.

#### Proposed Methodology
1. **Audio Branch:** 16 kHz normalized waveform → `AudioEncoder` (Wav2Vec2).
2. **Visual Branch:** 25 FPS video → 96×96 lip crops → `VisualEncoder` (3D-CNN + BiGRU).
3. **Temporal Alignment & Fusion:** Linear temporal alignment + Concatenation / Cross-Attention fusion.
4. **Decoding & Evaluation:** Character-level CTC decoding evaluated with WER, CER, and SNR robustness.

#### Genuine References
1. Shi, B., Hsu, W.-N., Lakhotia, K., & Mohamed, A. (2022). *Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction (AV-HuBERT)*. ICLR 2022.
2. Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS 2020.
3. Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). *An audio-visual corpus for speech perception and automatic speech recognition (GRID)*. JASA.
"""
)
