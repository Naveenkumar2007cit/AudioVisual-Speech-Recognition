"""Video preprocessing and lip-region extraction for AudioVision AI."""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from config.settings import LIP_CROP_SIZE, VIDEO_FPS


class VideoValidationError(ValueError):
    """Raised when a video file fails validation checks."""


def extract_video_frames(
    video_path: Union[str, Path],
    target_fps: int = VIDEO_FPS,
) -> Tuple[List[np.ndarray], float]:
    """Extract RGB frames from a video file, resampled to target_fps.

    Returns:
        Tuple of (list of RGB uint8 frames, effective_fps).
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoValidationError(f"Could not open video file: {path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or float(target_fps)
    frames: List[np.ndarray] = []
    frame_idx = 0
    step = max(orig_fps / target_fps, 1.0)
    next_keep = 0.0

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx >= next_keep:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                next_keep += step
            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise VideoValidationError(f"No frames extracted from video: {path}")

    return frames, float(target_fps)


def _crop_mouth_with_haar(frame_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Fallback mouth-region crop using OpenCV Haar Cascade face detection."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    # Lower-center third of the detected face corresponds to the mouth region
    mouth_y1 = y + int(0.60 * h)
    mouth_y2 = y + int(0.95 * h)
    mouth_x1 = x + int(0.25 * w)
    mouth_x2 = x + int(0.75 * w)

    h_img, w_img = frame_rgb.shape[:2]
    mouth_y1, mouth_y2 = max(0, mouth_y1), min(h_img, mouth_y2)
    mouth_x1, mouth_x2 = max(0, mouth_x1), min(w_img, mouth_x2)

    if mouth_y2 <= mouth_y1 or mouth_x2 <= mouth_x1:
        return None
    return frame_rgb[mouth_y1:mouth_y2, mouth_x1:mouth_x2]


def extract_lip_regions(
    frames: List[np.ndarray],
    crop_size: Tuple[int, int] = LIP_CROP_SIZE,
    grayscale: bool = True,
) -> np.ndarray:
    """Extract, resize, and normalize lip-region crops from RGB frames.

    Returns:
        NumPy array of shape (T, H, W) if grayscale else (T, H, W, 3), float32 in [0, 1].
    """
    crops: List[np.ndarray] = []
    last_valid: Optional[np.ndarray] = None

    for frame in frames:
        mouth = _crop_mouth_with_haar(frame)
        if mouth is None:
            if last_valid is not None:
                mouth = last_valid
            else:
                # Center-lower fallback if no face is detected in the first frame
                h, w = frame.shape[:2]
                mouth = frame[int(h * 0.55) : int(h * 0.85), int(w * 0.3) : int(w * 0.7)]
        else:
            last_valid = mouth

        resized = cv2.resize(mouth, crop_size, interpolation=cv2.INTER_AREA)
        if grayscale:
            resized = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        crops.append(resized.astype(np.float32) / 255.0)

    return np.stack(crops, axis=0)
