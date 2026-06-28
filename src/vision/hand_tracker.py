"""
starkhand-lab — Hand Tracker Module
=====================================
Wraps the **MediaPipe Tasks HandLandmarker** (v0.10+) in a clean, reusable
class that:
  1. Downloads the official hand_landmarker.task model on first run.
  2. Manages the HandLandmarker lifecycle (VIDEO running mode).
  3. Applies horizontal frame flip for natural "mirror" interaction.
  4. Extracts 21 3-D normalised landmarks into a typed LandmarkData
     dataclass for downstream consumption.

MediaPipe Tasks API vs Legacy Solutions API
-------------------------------------------
From MediaPipe 0.10 onward, the legacy ``mp.solutions.hands`` interface was
removed in favour of the Tasks API:
  • ``mediapipe.tasks.vision.HandLandmarker``   ← detector class
  • ``mediapipe.tasks.vision.RunningMode``       ← VIDEO / LIVE_STREAM / IMAGE
  • ``mediapipe.tasks.BaseOptions``              ← model path config
  • ``mediapipe.Image``                          ← frame wrapper

In VIDEO running mode, ``detect_for_video(mp_image, timestamp_ms)`` runs
synchronously and returns results directly (no callback needed).

MediaPipe Landmark Index Reference (0-20):
  0  = WRIST
  1  = THUMB_CMC      2  = THUMB_MCP      3  = THUMB_IP       4  = THUMB_TIP
  5  = INDEX_MCP      6  = INDEX_PIP      7  = INDEX_DIP       8  = INDEX_TIP
  9  = MIDDLE_MCP    10  = MIDDLE_PIP    11  = MIDDLE_DIP      12 = MIDDLE_TIP
  13 = RING_MCP      14 = RING_PIP       15 = RING_DIP         16 = RING_TIP
  17 = PINKY_MCP     18 = PINKY_PIP      19 = PINKY_DIP        20 = PINKY_TIP
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import mediapipe.tasks as tasks
import numpy as np

from utils.config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model management
# ---------------------------------------------------------------------------

# Official MediaPipe hand landmarker model (Lite variant, ~8 MB)
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "hand_landmarker.task"


def _ensure_model() -> Path:
    """
    Download the HandLandmarker .task model if not already present.

    The model is cached at the project root (``hand_landmarker.task``) so
    subsequent runs do not re-download it.

    Returns
    -------
    Path
        Absolute path to the model file.

    Raises
    ------
    RuntimeError
        If the download fails.
    """
    if _MODEL_PATH.exists():
        logger.info("Model found at %s — skipping download.", _MODEL_PATH)
        return _MODEL_PATH

    logger.info(
        "Downloading hand_landmarker.task model (~8 MB) from MediaPipe CDN…"
    )
    try:
        urllib.request.urlretrieve(_MODEL_URL, str(_MODEL_PATH))
        logger.info("Model downloaded to %s", _MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download the MediaPipe hand landmarker model.\n"
            f"URL: {_MODEL_URL}\n"
            f"Error: {exc}\n"
            f"You can manually download it and place it at:\n  {_MODEL_PATH}"
        ) from exc
    return _MODEL_PATH


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Landmark3D:
    """Normalised (x, y, z) coordinates for a single MediaPipe landmark.

    Coordinate ranges:
      x ∈ [0, 1]  — horizontal (post-flip: 0 = left edge of frame)
      y ∈ [0, 1]  — vertical   (0 = top edge of frame)
      z           — relative depth in normalised wrist units (negative = closer)
    """
    x: float
    y: float
    z: float

    def as_array(self) -> np.ndarray:
        """Return the landmark as a NumPy (3,) float32 array."""
        return np.array([self.x, self.y, self.z], dtype=np.float32)

    def as_2d_array(self) -> np.ndarray:
        """Return only (x, y) as a NumPy (2,) float32 array — for 2-D ops."""
        return np.array([self.x, self.y], dtype=np.float32)


@dataclass
class LandmarkData:
    """
    Container for all 21 hand landmarks plus derived metadata for one
    detected hand in a single frame.

    Attributes
    ----------
    landmarks : list[Landmark3D]
        Ordered list of 21 Landmark3D objects (indices match MediaPipe spec).
    handedness : str
        'Left' or 'Right' as classified by MediaPipe.
    frame_shape : tuple[int, int]
        (height, width) of the source frame, used for pixel-space conversions.
    """
    landmarks: list[Landmark3D] = field(default_factory=list)
    handedness: str = "Unknown"
    frame_shape: tuple[int, int] = (0, 0)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def get(self, index: int) -> Landmark3D:
        """Return the landmark at *index* with bounds checking."""
        if not 0 <= index <= 20:
            raise IndexError(f"Landmark index must be 0-20, got {index}.")
        return self.landmarks[index]

    def to_pixel(self, index: int) -> tuple[int, int]:
        """
        Convert a normalised landmark to integer pixel coordinates.

        Pixel conversion:
          px = round(x_norm * frame_width)
          py = round(y_norm * frame_height)
        """
        lm = self.get(index)
        h, w = self.frame_shape
        return int(lm.x * w), int(lm.y * h)

    def euclidean_distance(self, idx_a: int, idx_b: int) -> float:
        """
        Compute the normalised Euclidean distance between two landmarks using
        only (x, y) components (z is ignored to avoid depth-estimation noise).

        Distance formula:  d = √[(xA−xB)² + (yA−yB)²]
        """
        a = self.get(idx_a).as_2d_array()
        b = self.get(idx_b).as_2d_array()
        return float(np.linalg.norm(a - b))


# ---------------------------------------------------------------------------
# Hand Tracker
# ---------------------------------------------------------------------------

class HandTracker:
    """
    High-level wrapper around MediaPipe Tasks HandLandmarker for real-time
    hand tracking in video-stream mode.

    Usage
    -----
    ::

        tracker = HandTracker()
        with tracker:
            ret, frame = cap.read()
            landmark_data = tracker.process(frame, timestamp_ms)
            annotated = tracker.draw_landmarks(frame, timestamp_ms)

    The context manager calls ``close()`` on exit.  You may also call
    ``close()`` manually.

    Parameters
    ----------
    model_path : Path | None
        Path to the ``.task`` model file.  If None, the model is
        auto-downloaded to the project root on first instantiation.
    """

    # Drawing utilities from the new Tasks API
    _draw_utils   = tasks.vision.drawing_utils
    _draw_styles  = tasks.vision.drawing_styles
    _connections  = tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    def __init__(self, model_path: Optional[Path] = None) -> None:
        """Initialise HandLandmarker in VIDEO running mode."""
        resolved_model = model_path or _ensure_model()

        base_options = tasks.BaseOptions(model_asset_path=str(resolved_model))
        options = tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=tasks.vision.RunningMode.VIDEO,
            num_hands=MAX_NUM_HANDS,
            min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = tasks.vision.HandLandmarker.create_from_options(options)
        logger.info(
            "HandTracker (Tasks API) initialised — model=%s, "
            "detection_conf=%.2f, tracking_conf=%.2f",
            resolved_model.name,
            MIN_DETECTION_CONFIDENCE,
            MIN_TRACKING_CONFIDENCE,
        )

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """Release the HandLandmarker and free resources."""
        self._landmarker.close()
        logger.info("HandTracker closed.")

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process(
        self,
        frame: np.ndarray,
        timestamp_ms: int,
    ) -> Optional[LandmarkData]:
        """
        Process a single BGR camera frame and return landmark data.

        Pipeline
        --------
        1. **Horizontal flip** (``cv2.flip(frame, 1)``):
           Mirrors the image so that the user's right hand appears on the
           right side of the display — the natural "looking in a mirror"
           interaction model (HCI heuristic: match the real world).

        2. **BGR → RGB**:
           OpenCV reads in BGR; MediaPipe Tasks API expects RGB.

        3. **Wrap in ``mediapipe.Image``**:
           The Tasks API requires frames wrapped in ``mp.Image`` with the
           ``IMAGE_FORMAT_SRGB`` format.

        4. **``detect_for_video``**:
           Runs synchronous hand detection + landmark regression.
           The ``timestamp_ms`` must be monotonically increasing.

        5. **Landmark extraction**:
           Wraps the raw normalised values into ``Landmark3D`` objects
           and packages them in a ``LandmarkData`` container.

        Parameters
        ----------
        frame : np.ndarray
            Raw BGR frame from ``cv2.VideoCapture.read()``.
        timestamp_ms : int
            Monotonically increasing timestamp in milliseconds.
            Use ``int(time.perf_counter() * 1000)``.

        Returns
        -------
        LandmarkData | None
            Populated data object if a hand is detected, else ``None``.
        """
        # Step 1 — Mirror the frame for intuitive UX
        frame_flipped = cv2.flip(frame, 1)

        # Step 2 — BGR → RGB
        rgb = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2RGB)

        # Step 3 — Wrap in MediaPipe Image container
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Step 4 — Run synchronous video-mode detection
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None  # No hand detected

        # Step 5 — Extract the first hand's landmarks
        raw_lms = result.hand_landmarks[0]

        handedness_label = "Unknown"
        if result.handedness:
            handedness_label = result.handedness[0][0].display_name

        h, w = frame_flipped.shape[:2]
        landmarks = [
            Landmark3D(x=lm.x, y=lm.y, z=lm.z)
            for lm in raw_lms
        ]

        return LandmarkData(
            landmarks=landmarks,
            handedness=handedness_label,
            frame_shape=(h, w),
        )

    # ------------------------------------------------------------------
    # Unified process + draw (single inference per frame)
    # ------------------------------------------------------------------

    def process_and_draw(
        self,
        frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[np.ndarray, Optional[LandmarkData]]:
        """
        Single-inference method that runs detection ONCE and returns both:
          • The annotated display frame (flipped, skeleton drawn)
          • LandmarkData for gesture detection

        This is the **preferred call-site** in the main loop.  Calling
        ``draw_landmarks`` and ``process`` separately would run TWO
        MediaPipe inferences per frame and would require incrementing the
        timestamp between calls to satisfy the monotonic constraint.

        Pipeline
        --------
        1. Flip frame horizontally (mirror UX).
        2. BGR → RGB.
        3. Wrap in ``mp.Image``.
        4. Call ``detect_for_video`` once.
        5. Draw skeleton on the flipped frame.
        6. Extract landmark data from the same result object.

        Parameters
        ----------
        frame : np.ndarray
            Raw BGR frame from ``cv2.VideoCapture.read()``.
        timestamp_ms : int
            Monotonically increasing timestamp in milliseconds.
            Derive via: ``int((time.perf_counter() - start_time) * 1000)``

        Returns
        -------
        tuple[np.ndarray, LandmarkData | None]
            (annotated_frame, landmark_data_or_None)
        """
        # Step 1 — Mirror for intuitive UX
        frame_flipped = cv2.flip(frame, 1)

        # Step 2 — BGR → RGB (MediaPipe requirement)
        rgb = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2RGB)

        # Step 3 — Wrap in MediaPipe Image container
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Step 4 — Single synchronous inference
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        # Step 5 — Draw skeleton onto the flipped frame
        if result.hand_landmarks:
            for lms in result.hand_landmarks:
                self._draw_utils.draw_landmarks(
                    frame_flipped,
                    lms,
                    self._connections,
                    self._draw_styles.get_default_hand_landmarks_style(),
                    self._draw_styles.get_default_hand_connections_style(),
                )

        # Step 6 — Extract landmark data from the same result
        landmark_data: Optional[LandmarkData] = None
        if result.hand_landmarks:
            raw_lms = result.hand_landmarks[0]
            handedness_label = "Unknown"
            if result.handedness:
                handedness_label = result.handedness[0][0].display_name
            h, w = frame_flipped.shape[:2]
            landmark_data = LandmarkData(
                landmarks=[Landmark3D(x=lm.x, y=lm.y, z=lm.z) for lm in raw_lms],
                handedness=handedness_label,
                frame_shape=(h, w),
            )

        return frame_flipped, landmark_data

    # ------------------------------------------------------------------
    # Compatibility wrappers (kept for standalone use / testing)
    # ------------------------------------------------------------------

    def draw_landmarks(self, frame: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Run inference and return the annotated frame only (no landmark data)."""
        annotated, _ = self.process_and_draw(frame, timestamp_ms)
        return annotated

    def process(self, frame: np.ndarray, timestamp_ms: int) -> Optional[LandmarkData]:
        """Run inference and return landmark data only (no annotated frame)."""
        _, data = self.process_and_draw(frame, timestamp_ms)
        return data
