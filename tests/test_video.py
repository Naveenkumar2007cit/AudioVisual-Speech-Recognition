"""Unit tests for video preprocessing and synchronization."""

import cv2
import numpy as np

from src.preprocessing.synchronization import (
    parse_grid_align_file,
    split_dataset,
    synchronize_audio_video,
)
from src.preprocessing.video_processor import extract_lip_regions, extract_video_frames


def test_extract_video_frames_and_lip_regions(tmp_path):
    video_path = tmp_path / "sample.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (160, 120))
    for _ in range(15):
        frame = np.full((120, 160, 3), 128, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    frames, fps = extract_video_frames(video_path, target_fps=25)
    assert fps == 25.0
    assert len(frames) == 15

    lips = extract_lip_regions(frames, crop_size=(96, 96), grayscale=True)
    assert lips.shape == (15, 96, 96)
    assert lips.dtype == np.float32
    assert 0.0 <= lips.min() <= lips.max() <= 1.0


def test_synchronize_audio_video():
    waveform = np.zeros(24000, dtype=np.float32)  # 1.5s at 16kHz
    video = np.zeros((25, 96, 96), dtype=np.float32)  # 1.0s at 25fps
    aligned_a, aligned_v = synchronize_audio_video(waveform, video)
    assert len(aligned_a) == 16000
    assert len(aligned_v) == 25


def test_parse_grid_align_file(tmp_path):
    align_path = tmp_path / "bbaf2n.align"
    align_path.write_text("0 23750 sil\n23750 29500 bin\n29500 34000 blue\n34000 40000 sil\n")
    assert parse_grid_align_file(align_path) == "bin blue"


def test_split_dataset_no_leakage():
    items = [f"utt_{i}" for i in range(20)]
    splits = split_dataset(items, seed=42)
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(train) + len(val) + len(test) == 20
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
