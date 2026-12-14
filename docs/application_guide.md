# AudioVision AI – Application Guide

## 1. Installation & Dependencies
All dependencies are listed in `requirements.txt` and installed in `.venv`.

## 2. Running the Application
From `d:\Deep Learning PBL`:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 3. Pages
1. **1_Home.py:** Project overview, workflow, technology stack, and live dataset/checkpoint status.
2. **2_Audio_Recognition.py:** Upload WAV/FLAC/OGG, preprocess to 16 kHz, visualize waveform, and run pretrained Wav2Vec2 baseline inference.
3. **3_Lip_Reading.py:** Upload video, extract 25 FPS frames and 96×96 lip crops; displays training-pending notice if `visual_encoder.pt` is absent.
4. **4_Audio_Visual_Recognition.py:** Upload synchronized audio + video, align modalities; displays training-pending notice if `audio_visual_fusion.pt` is absent.
5. **5_Noise_Robustness.py:** Apply controlled SNR noise (`20, 10, 0, -5 dB`), play clean vs. noisy audio, and compare waveforms.
6. **6_Model_Evaluation.py:** Load genuine CSV results from `experiments/results/` and plot WER/CER.
7. **7_About_Project.py:** Research gap, methodology, and references.

## 4. Current Limitations
- Visual-only and Audio-Visual Fusion inference require trained checkpoints (`checkpoints/visual_encoder.pt` and `checkpoints/audio_visual_fusion.pt`).
- Full dataset evaluation requires downloading and preprocessing the GRID Corpus.
