"""
stark-interaction-engine — HandPose Model
==========================================
MediaPipe-agnostic representation of a single hand state.

Design contract
---------------
InteractionStrategies MUST only consume HandPose — never LandmarkData or
any MediaPipe-specific type.  This boundary ensures strategies remain
portable: swapping the vision backend (e.g., MediaPipe → Ultraleap) only
requires updating the factory method ``HandPose.from_landmark_data()``,
without touching any strategy code.

HandPose is built once per frame by ``main_debug_cube.py`` and passed
directly to ``InteractionEngine.update()``.

Fields
------
is_detected : bool
    True if a hand was found in the current frame.  Strategies MUST check
    this before using other fields.

timestamp_ms : int
    Monotonically increasing frame timestamp in milliseconds.
    Derived from ``time.perf_counter()`` in the main loop.

position : tuple[float, float]
    Normalised (x, y) position of the hand interaction centre.
    Defined as the midpoint between Thumb Tip (L4) and Index Tip (L8).
    Range: [0.0, 1.0] per axis, origin at top-left of mirrored frame.

pinch_distance : float
    Normalised Euclidean distance between Thumb Tip (L4) and Index Tip (L8).
    Range approximately [0.0, 0.5].  Smaller = fingers closer together.

pinch_active : bool
    High-level pinch state flag.  Built using the same hysteresis/sticky-grab
    logic as gesture_detector.py (cube mode).
    Note: RelativeGrabStrategy manages its OWN internal sticky state from
    pinch_distance; this field is provided for strategies that want a
    pre-filtered boolean.

roll_angle : float
    Wrist roll angle in degrees, computed from the vector L5→L17
    (Index MCP to Pinky MCP).
    Range: approximately [-90°, +90°] in typical interaction postures.

confidence : float | None
    Detection confidence from the underlying tracker, if available.
    Not all backends provide this; None means unknown.

raw_landmarks : object | None
    Reference to the original ``LandmarkData`` object from hand_tracker.py.
    Populated ONLY when ``include_raw=True`` is passed to the factory.
    Strategies MUST NOT read this field — it is reserved for debug tooling
    and visualisation code in the main loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # Avoid a hard import of vision at runtime for strategy modules
    from vision.hand_tracker import LandmarkData


@dataclass
class HandPose:
    """
    Abstracted, MediaPipe-agnostic snapshot of a hand in a single frame.

    All fields use normalised coordinate space [0, 1] unless noted.
    Strategies must always gate on ``is_detected`` first.
    """

    # ── Presence ─────────────────────────────────────────────────────────
    is_detected: bool = False
    """True if a hand was found in this frame."""

    timestamp_ms: int = 0
    """Frame timestamp in milliseconds (monotonically increasing)."""

    # ── Position ─────────────────────────────────────────────────────────
    position: tuple[float, float] = (0.5, 0.5)
    """
    Normalised (x, y) of the interaction centre.
    Midpoint of Thumb Tip (L4) and Index Tip (L8).
    """

    # ── Pinch ─────────────────────────────────────────────────────────────
    pinch_distance: float = 1.0
    """Normalised distance L4→L8.  Small value ≈ pinching."""

    pinch_active: bool = False
    """
    Pre-filtered sticky pinch state.
    Computed with hysteresis in the factory (PINCH_START / RELEASE thresholds).
    """

    # ── Orientation ───────────────────────────────────────────────────────
    roll_angle: float = 0.0
    """Wrist roll in degrees.  Computed from vector L5→L17."""

    # ── Metadata ─────────────────────────────────────────────────────────
    confidence: Optional[float] = None
    """Tracker detection confidence [0, 1], or None if unavailable."""

    raw_landmarks: Optional[object] = field(default=None, repr=False)
    """
    Original LandmarkData reference — debug only.
    Populated only when include_raw=True in from_landmark_data().
    Strategies MUST NOT use this field.
    """

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def not_detected(cls, timestamp_ms: int) -> "HandPose":
        """Return a sentinel HandPose representing an absent hand."""
        return cls(is_detected=False, timestamp_ms=timestamp_ms)

    @classmethod
    def from_landmark_data(
        cls,
        data: "LandmarkData",
        timestamp_ms: int,
        *,
        pinch_active: bool = False,
        include_raw: bool = False,
    ) -> "HandPose":
        """
        Build a HandPose from a MediaPipe LandmarkData object.

        This is the only place where LandmarkData is consumed by the engine.
        Everything downstream operates exclusively on HandPose.

        Parameters
        ----------
        data : LandmarkData
            Raw landmark data from HandTracker.process_and_draw().
            Must contain at least 21 landmarks.

        timestamp_ms : int
            Current frame timestamp (from main loop perf counter).

        pinch_active : bool
            Pre-computed sticky-grab boolean (managed by the caller using
            hysteresis logic from gesture_detector or equivalent).

        include_raw : bool
            If True, stores the original LandmarkData in raw_landmarks.
            Use only for debug overlays — never in strategy logic.

        Returns
        -------
        HandPose
            Fully populated pose snapshot for this frame.

        Raises
        ------
        ValueError
            If data.landmarks has fewer than 21 entries.
        """
        if len(data.landmarks) < 21:
            raise ValueError(
                f"LandmarkData must have 21 landmarks, got {len(data.landmarks)}"
            )

        # ── Interaction centre: midpoint of Thumb Tip (L4) & Index Tip (L8) ──
        thumb = data.get(4)   # THUMB_TIP
        index = data.get(8)   # INDEX_TIP
        cx = (thumb.x + index.x) * 0.5
        cy = (thumb.y + index.y) * 0.5

        # ── Pinch distance: L4 → L8 (2-D Euclidean, normalised) ──────────
        pinch_dist = data.euclidean_distance(4, 8)

        # ── Wrist roll angle: vector L5 (Index MCP) → L17 (Pinky MCP) ────
        l5  = data.get(5)    # INDEX_MCP
        l17 = data.get(17)   # PINKY_MCP
        roll_deg = math.degrees(math.atan2(l17.y - l5.y, l17.x - l5.x))

        return cls(
            is_detected=True,
            timestamp_ms=timestamp_ms,
            position=(cx, cy),
            pinch_distance=pinch_dist,
            pinch_active=pinch_active,
            roll_angle=roll_deg,
            confidence=None,   # MediaPipe Tasks API does not expose per-frame confidence
            raw_landmarks=data if include_raw else None,
        )

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def x(self) -> float:
        """Horizontal component of the interaction centre."""
        return self.position[0]

    @property
    def y(self) -> float:
        """Vertical component of the interaction centre."""
        return self.position[1]

    def __repr__(self) -> str:
        return (
            f"HandPose(detected={self.is_detected}, t={self.timestamp_ms}ms, "
            f"pos=({self.x:.3f},{self.y:.3f}), pinch={self.pinch_distance:.3f}, "
            f"pinch_active={self.pinch_active}, roll={self.roll_angle:.1f}°)"
        )
