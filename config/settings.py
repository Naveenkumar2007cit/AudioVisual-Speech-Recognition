"""Central configuration for AudioVision AI."""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"

# Experiments directory
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments" / "results"

# Audio settings
AUDIO_SAMPLE_RATE = 16000
MIN_AUDIO_DURATION_SEC = 0.5
MAX_AUDIO_DURATION_SEC = 15.0

# Video / Lip-region settings
VIDEO_FPS = 25
LIP_CROP_SIZE = (96, 96)  # (width, height)

# Reproducibility
RANDOM_SEED = 42

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
