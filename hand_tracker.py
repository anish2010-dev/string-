"""MediaPipe hand tracking with smoothing and normalized outputs."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


HAND_LANDMARK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass
class HandResult:
    """Tracking output for a single frame."""

    hands: list[dict[str, Any]]
    status: str
    error: str | None = None


class HandTracker:
    """Track up to two hands and smooth landmark jitter."""

    def __init__(
        self,
        smoothing_factor: float = 0.35,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.6,
        mirror: bool = True,
    ) -> None:
        self.smoothing_factor = float(np.clip(smoothing_factor, 0.0, 1.0))
        self.mirror = mirror
        self._smoothed: dict[str, np.ndarray] = {}
        self._model_path = self._ensure_model_file()

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(self._model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def empty_result(self, error: str | None = None) -> HandResult:
        return HandResult(hands=[], status="Tracking unavailable", error=error)

    def process(self, frame_bgr: np.ndarray) -> HandResult:
        """Process a BGR frame and return pixel-space landmark data."""

        frame = frame_bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(
            image_format=ImageFormat.SRGB,
            data=rgb,
        )
        timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
        results = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        height, width = frame.shape[:2]
        hands: list[dict[str, Any]] = []

        landmarks_list = results.hand_landmarks or []
        handedness_list = results.handedness or []
        if not landmarks_list:
            self._smoothed.clear()
            return HandResult(hands=[], status="No hands detected")

        for index, hand_landmarks in enumerate(landmarks_list):
            handedness = "Unknown"
            score = 0.0
            if index < len(handedness_list):
                category = handedness_list[index][0]
                handedness = category.category_name or "Unknown"
                score = float(category.score)

            raw_points = np.array(
                [
                    [lm.x * width, lm.y * height, lm.z]
                    for lm in hand_landmarks
                ],
                dtype=np.float32,
            )
            key = handedness if handedness != "Unknown" else f"hand_{index}"
            if key in self._smoothed:
                raw_points = (
                    self.smoothing_factor * raw_points
                    + (1.0 - self.smoothing_factor) * self._smoothed[key]
                )
            self._smoothed[key] = raw_points

            points_2d = [(float(x), float(y)) for x, y, _ in raw_points]
            xs = raw_points[:, 0]
            ys = raw_points[:, 1]
            bbox = (
                float(xs.min()),
                float(ys.min()),
                float(xs.max()),
                float(ys.max()),
            )
            hand = {
                "id": key,
                "handedness": handedness,
                "score": score,
                "landmarks": points_2d,
                "index_tip": points_2d[8],
                "thumb_tip": points_2d[4],
                "middle_tip": points_2d[12],
                "wrist": points_2d[0],
                "bbox": bbox,
            }
            hands.append(hand)

        return HandResult(
            hands=hands,
            status=f"Tracking {len(hands)} hand{'s' if len(hands) != 1 else ''}",
        )

    def _ensure_model_file(self) -> Path:
        model_dir = Path(__file__).resolve().parent / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "hand_landmarker.task"
        if model_path.exists() and model_path.stat().st_size > 0:
            return model_path

        try:
            urllib.request.urlretrieve(HAND_LANDMARK_MODEL_URL, model_path)
        except OSError as exc:  # pragma: no cover - network/device dependent
            raise RuntimeError(
                "Could not download MediaPipe hand model."
            ) from exc
        return model_path
