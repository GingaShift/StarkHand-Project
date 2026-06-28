"""
starkhand-lab — Gesture Detector Module (v3 — Closed Fist / Poing Fermé)
=========================================================================
Implements a finite-state machine (FSM) that classifies hand landmark data
into discrete gesture states and computes ABSOLUTE orientation deviations
for 3-D camera control via a Closed Fist gesture.

═══════════════════════════════════════════════════════════════════════════
REFACTOR v3: Closed Fist replaces Claw/GRAB
═══════════════════════════════════════════════════════════════════════════

Why Closed Fist?
----------------
The previous Claw gesture required partial finger extension — creating an
ambiguous zone where fingertip occlusion against the palm caused flickering
detection.  A fully-closed fist presents the KNUCKLE ROW to the camera,
which MediaPipe tracks with extremely high confidence regardless of lighting
or viewing angle.

Fist Detection Rule (two conditions, both required)
---------------------------------------------------
1. All four fingers fully curled:
   dist(TIP, MCP) < FIST_FINGER_CURL_THRESHOLD  for each of:
     Index  (L8  → L5)
     Middle (L12 → L9)
     Ring   (L16 → L13)
     Pinky  (L20 → L17)

2. Thumb folded over fist (not extended):
   dist(Thumb TIP L4, Index MCP L5) < FIST_THUMB_FOLD_THRESHOLD

Orientation Anchor — Rigid Triangle (v3)
-----------------------------------------
At FIST_ACTIVE entry, the orientation matrix is frozen using three stable,
occlusion-resistant landmarks that form the dorsal hand triangle:

    Wrist [0]      — proximal reference, maximally stable
    Index MCP [5]  — radial metacarpal head (knuckle)
    Pinky MCP [17] — ulnar metacarpal head (knuckle)

The "orientation vector" is computed as:
    V = midpoint(L5, L17) − L0

This centroid-to-wrist axis is more stable than the single L9−L0 axis
used in v2, because averaging L5 and L17 cancels lateral sway.

Anchor frozen at activation (V₀).  Each subsequent frame emits:
    Error_Yaw   = V_current.x − V₀.x
    Error_Pitch = V_current.y − V₀.y

FSM States
----------
  IDLE         → no recognised gesture
  FIST_ACTIVE  → Closed Fist gesture active; absolute rotation + scale deltas emitted

Depth / Zoom Signal (v3)
------------------------
Instead of MediaPipe's noisy Z coordinate, v3 tracks the 2-D Euclidean
distance between Wrist [0] and Middle MCP [9]:
    fist_scale = dist2D(L0, L9)

This "fist scale" encodes physical distance from the camera reliably
(closer hand → larger scale).  Scale deviation from anchor drives scroll.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np

from utils.config import (
    FIST_FINGER_CURL_THRESHOLD,
    FIST_THUMB_FOLD_THRESHOLD,
    OPEN_HAND_MIN_FINGER_EXTENSION,
    PINCH_START_THRESHOLD,
    PINCH_RELEASE_THRESHOLD,
    PINCH_RELEASE_FRAMES_TOLERANCE,
)
from vision.hand_tracker import LandmarkData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FSM state enumeration
# ---------------------------------------------------------------------------

class GestureState(Enum):
    """Finite-state-machine states for the gesture detector."""

    IDLE = auto()
    """No gesture active.  System is waiting for a recognised gesture."""

    FIST_ACTIVE = auto()
    """
    Closed Fist (Poing Fermé) is active.  The controller receives absolute
    rotation errors and fist-scale deviation to drive Fusion 360.
    """

    OPEN_HAND_ACTIVE = auto()
    """
    Open Hand (Main Ouverte) is active. Used primarily for the 3D debug cube mode.
    The controller receives the absolute (x, y) position of the hand center.
    """

    TRACKING_HAND = auto()
    """
    Hand is visible and tracked, but no interaction is active.
    Used in 'cube' mode.
    """

    GRABBING = auto()
    """
    Pinch grab active. The relative displacement controls the cube.
    """


# ---------------------------------------------------------------------------
# Result data container
# ---------------------------------------------------------------------------

@dataclass
class GestureResult:
    """
    Output of a single ``GestureDetector.update()`` call.

    Attributes
    ----------
    state : GestureState
        Current FSM state after processing the latest frame.
    delta_x : float
        Absolute horizontal error of the orientation vector from the frozen
        fist anchor.  Proxy for Yaw rotation error.
        Units: normalised image-space.  Positive = fist tilted rightward.
    delta_y : float
        Absolute vertical error of the orientation vector from the frozen
        fist anchor.  Proxy for Pitch rotation error.
        Units: normalised image-space.  Positive = fist tilted downward.
    delta_scale : float
        Absolute deviation of the current fist scale from the scale frozen
        at activation.  Used to drive Zoom In / Zoom Out via scroll.
        Positive = fist is bigger (hand closer) → Zoom In.
        Negative = fist is smaller (hand farther) → Zoom Out.
        Zero when IDLE.
    just_activated : bool
        True only in the first frame where FIST_ACTIVE was newly entered.
        Used by the controller to trigger exactly one keyDown + mouseDown.
    just_released : bool
        True only in the first frame where FIST_ACTIVE transitioned to IDLE.
        Used by the controller to trigger exactly one keyUp + mouseUp.
    orientation_vector : Optional[np.ndarray]
        Current V = midpoint(L5,L17) − L0 as (2,) array (normalised x, y).
        Useful for HUD visualisation.
    anchor_vector : Optional[np.ndarray]
        The locked anchor V₀.  Exposed for HUD deviation display.
    center_x : float
        Normalised X coordinate of the hand center (Middle MCP), used in OPEN_HAND.
    center_y : float
        Normalised Y coordinate of the hand center (Middle MCP), used in OPEN_HAND.
    pinch_distance : float
        Distance between thumb tip and index tip.
    is_pinching : bool
        True if the pinch grab is active.
    release_counter : int
        Current number of consecutive frames above the release threshold.
    max_release_frames : int
        Tolerance limit before pinch grab is formally released.
    roll_angle : float
        Z-axis rotation angle computed from hand horizontal vector (L17-L5).
    """
    state: GestureState = GestureState.IDLE
    delta_x: float = 0.0
    delta_y: float = 0.0
    delta_scale: float = 0.0
    just_activated: bool = False
    just_released: bool = False
    orientation_vector: Optional[np.ndarray] = None
    anchor_vector: Optional[np.ndarray] = None
    center_x: float = 0.0
    center_y: float = 0.0
    pinch_distance: float = 0.0
    is_pinching: bool = False
    release_counter: int = 0
    max_release_frames: int = 0
    roll_angle: float = 0.0


# ---------------------------------------------------------------------------
# Gesture Detector FSM
# ---------------------------------------------------------------------------

class GestureDetector:
    """
    Stateful FSM that processes per-frame ``LandmarkData`` and emits
    ``GestureResult`` objects with absolute rotation errors and fist-scale
    deviation for Fusion 360 camera control.

    v3 Changes vs v2
    ----------------
    • Gesture replaced: Claw/GRAB → Closed Fist (Poing Fermé).
    • Detection logic: all 4 finger TIP→MCP distances + thumb fold check.
    • Orientation anchor: rigid triangle Wrist[0], Index_MCP[5], Pinky_MCP[17].
    • Zoom signal: fist scale (dist2D L0→L9) replaces MediaPipe Z coordinate.
    • GestureResult.delta_z renamed delta_scale (semantically clearer).

    Usage
    -----
    ::

        detector = GestureDetector()
        result = detector.update(landmark_data)   # called every frame
        if result.state == GestureState.FIST_ACTIVE:
            controller.on_fist_move(result.delta_x, result.delta_y, result.delta_scale)
    """

    def __init__(self, mode: str = "fusion") -> None:
        self._mode = mode
        self._state: GestureState = GestureState.IDLE
        self._prev_state: GestureState = GestureState.IDLE

        # ── Rotation anchor ──────────────────────────────────────────────
        # V₀ is set ONCE at fist activation, NEVER updated during FIST_ACTIVE.
        self._anchor_vector: Optional[np.ndarray] = None

        # ── Scale anchor ─────────────────────────────────────────────────
        # S₀ = fist_scale at activation.  delta_scale = S_current - S₀.
        self._anchor_scale: Optional[float] = None
        
        # ── Pinch state ──────────────────────────────────────────────────
        self._is_pinching: bool = False
        self._release_counter: int = 0
        self._max_release_frames: int = PINCH_RELEASE_FRAMES_TOLERANCE

        logger.info(f"GestureDetector v3 initialised (Mode: {self._mode}).")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> GestureState:
        """Current FSM state."""
        return self._state

    def update(self, data: Optional[LandmarkData]) -> GestureResult:
        """
        Process one frame's landmark data through the FSM.

        Parameters
        ----------
        data : LandmarkData | None
            Landmark data from ``HandTracker.process_and_draw()``.
            Pass ``None`` when no hand is detected (triggers IDLE).

        Returns
        -------
        GestureResult
            Complete gesture state, absolute errors, and transition flags.
        """
        self._prev_state = self._state

        if data is None or len(data.landmarks) < 21:
            return self._transition_to_idle()

        if self._mode == "cube":
            # Mode V1.1.1 : Debug Cube avec Sticky Pinch Grab
            pinch_dist = data.euclidean_distance(4, 8)
            
            # Hysteresis update with frame tolerance
            if not self._is_pinching and pinch_dist < PINCH_START_THRESHOLD:
                self._is_pinching = True
                self._release_counter = 0
            elif self._is_pinching:
                if pinch_dist > PINCH_RELEASE_THRESHOLD:
                    self._release_counter += 1
                    if self._release_counter >= self._max_release_frames:
                        self._is_pinching = False
                        self._release_counter = 0
                else:
                    self._release_counter = 0 # reset tolerance if valid again

            if self._is_pinching:
                return self._handle_grabbing(data, pinch_dist)
            else:
                return self._handle_tracking_hand(data, pinch_dist)

        # Mode fusion classique
        if self._classify_fist(data):
            return self._handle_fist_active(data)
        elif self._classify_open_hand(data):
            return self._handle_open_hand_active(data)
        else:
            return self._transition_to_idle()

    def reset(self) -> None:
        """
        Hard-reset the FSM to IDLE and clear all anchor state.
        Call when the application loses focus or on explicit reset request.
        """
        self._state = GestureState.IDLE
        self._prev_state = GestureState.IDLE
        self._anchor_vector = None
        self._anchor_scale = None
        self._is_pinching = False
        self._release_counter = 0
        logger.info("GestureDetector reset to IDLE.")

    # ------------------------------------------------------------------
    # Private: Fist classification
    # ------------------------------------------------------------------

    def _classify_fist(self, data: LandmarkData) -> bool:
        """
        Determine whether the current landmark configuration matches the
        Closed Fist (Poing Fermé) gesture.

        Condition 1 — All four fingers fully curled into the palm:
          For each finger, the Euclidean distance between its TIP and its
          MCP (base knuckle) must be strictly below FIST_FINGER_CURL_THRESHOLD.

          Landmark pairs checked:
            Index  : (L8, L5)   — Tip to Index MCP
            Middle : (L12, L9)  — Tip to Middle MCP
            Ring   : (L16, L13) — Tip to Ring MCP
            Pinky  : (L20, L17) — Tip to Pinky MCP

        Condition 2 — Thumb folded over fist (not extended outward):
          dist(Thumb Tip L4, Index MCP L5) < FIST_THUMB_FOLD_THRESHOLD.
          Prevents false positives from thumbs-up or pointing gestures
          where the four fingers are curled but the thumb is open.

        Returns
        -------
        bool
            True if ALL conditions are satisfied simultaneously.
        """
        # Condition 1: all four fingers must be fully curled
        # (TIP, MCP) pairs — finger completely closed into the palm
        _FINGER_PAIRS = [
            (8,  5),   # Index:  Tip → Index MCP
            (12, 9),   # Middle: Tip → Middle MCP
            (16, 13),  # Ring:   Tip → Ring MCP
            (20, 17),  # Pinky:  Tip → Pinky MCP
        ]
        for tip_idx, mcp_idx in _FINGER_PAIRS:
            if data.euclidean_distance(tip_idx, mcp_idx) >= FIST_FINGER_CURL_THRESHOLD:
                return False  # This finger is not sufficiently curled

        # Condition 2: thumb must be folded over/near the fist
        # (Thumb Tip L4 close to Index MCP L5)
        if data.euclidean_distance(4, 5) >= FIST_THUMB_FOLD_THRESHOLD:
            return False  # Thumb is extended — not a fist

        return True

    def _classify_open_hand(self, data: LandmarkData) -> bool:
        """
        Determine if the hand is open (fingers extended).
        Requires at least 3 out of 4 non-thumb fingers to be extended past the threshold.
        """
        extended_count = 0
        _FINGER_PAIRS = [(8, 5), (12, 9), (16, 13), (20, 17)]
        for tip_idx, mcp_idx in _FINGER_PAIRS:
            if data.euclidean_distance(tip_idx, mcp_idx) >= OPEN_HAND_MIN_FINGER_EXTENSION:
                extended_count += 1
        return extended_count >= 3

    # ------------------------------------------------------------------
    # Private: FSM transitions
    # ------------------------------------------------------------------

    def _handle_fist_active(self, data: LandmarkData) -> GestureResult:
        """
        Handle the FIST_ACTIVE state: lock anchors on first entry, then
        compute absolute orientation errors and scale deviation each frame.

        Absolute Anchoring Invariant
        ----------------------------
        self._anchor_vector is WRITTEN once (just_activated frame) and then
        only READ for all subsequent frames within the same fist gesture.
        This eliminates cumulative drift — returning the fist to its original
        orientation produces exactly zero errors.

        Scale Zoom Tracking
        -------------------
        Fist scale = dist2D(Wrist[0], Middle_MCP[9]).  Anchored at activation.
        Positive delta_scale = fist grew (hand closer) → Zoom In.
        Negative delta_scale = fist shrank (hand farther) → Zoom Out.
        """
        just_activated = (self._prev_state == GestureState.IDLE)
        self._state = GestureState.FIST_ACTIVE

        orientation_vector = self._compute_orientation_vector(data)
        current_scale = self._compute_fist_scale(data)

        if just_activated or self._anchor_vector is None:
            # ── ANCHOR LOCK ─────────────────────────────────────────────
            # Freeze V₀ and S₀ at the exact moment of fist activation.
            # These are NEVER updated for the duration of this gesture.
            self._anchor_vector = orientation_vector.copy()
            self._anchor_scale = current_scale

            logger.debug(
                "Fist ACTIVATED — frozen anchor V₀=%s  S₀=%.4f",
                self._anchor_vector, self._anchor_scale,
            )

            # Return zero errors on the activation frame (no deviation yet)
            return GestureResult(
                state=GestureState.FIST_ACTIVE,
                delta_x=0.0,
                delta_y=0.0,
                delta_scale=0.0,
                just_activated=True,
                just_released=False,
                orientation_vector=orientation_vector,
                anchor_vector=self._anchor_vector.copy(),
            )

        # ── ABSOLUTE ERROR COMPUTATION ───────────────────────────────────
        # Error = V_current − V₀  (frozen anchor, NEVER V_prev)
        # Maps orientation deviation to a velocity signal (not position):
        #   • At anchor → Error ≈ 0 → zero speed → camera stops perfectly
        #   • Tilted    → Error > 0 → constant speed proportional to tilt
        #   • Returned  → Error → 0 → smooth deceleration to zero, no drift
        error_vec = orientation_vector - self._anchor_vector
        delta_scale = current_scale - self._anchor_scale  # type: ignore[operator]

        logger.debug(
            "Fist ACTIVE — V=%s  V₀=%s  Err=(%.4f, %.4f)  ΔS=%.4f",
            orientation_vector, self._anchor_vector,
            error_vec[0], error_vec[1], delta_scale,
        )

        return GestureResult(
            state=GestureState.FIST_ACTIVE,
            delta_x=float(error_vec[0]),
            delta_y=float(error_vec[1]),
            delta_scale=float(delta_scale),
            just_activated=False,
            just_released=False,
            orientation_vector=orientation_vector,
            anchor_vector=self._anchor_vector.copy(),
        )

    def _handle_open_hand_active(self, data: LandmarkData) -> GestureResult:
        """
        Handle the OPEN_HAND_ACTIVE state: emit the raw center position.
        Used primarily for the Debug Cube mode.
        """
        just_activated = (self._prev_state == GestureState.IDLE or self._prev_state == GestureState.FIST_ACTIVE)
        self._state = GestureState.OPEN_HAND_ACTIVE

        # Use Landmark 9 (Middle MCP) as the center reference
        center = data.get(9)

        return GestureResult(
            state=GestureState.OPEN_HAND_ACTIVE,
            delta_x=0.0,
            delta_y=0.0,
            delta_scale=0.0,
            just_activated=just_activated,
            just_released=False,
            orientation_vector=None,
            anchor_vector=None,
            center_x=center.x,
            center_y=center.y,
        )

    def _handle_tracking_hand(self, data: LandmarkData, pinch_dist: float) -> GestureResult:
        just_released = (self._prev_state == GestureState.GRABBING)
        self._state = GestureState.TRACKING_HAND
        
        # Le milieu du pouce et de l'index sert de centre de tracking
        thumb = data.get(4)
        index = data.get(8)
        cx = (thumb.x + index.x) / 2.0
        cy = (thumb.y + index.y) / 2.0

        # Roll calculation using L5 (Index MCP) and L17 (Pinky MCP)
        l5 = data.get(5)
        l17 = data.get(17)
        roll = math.degrees(math.atan2(l17.y - l5.y, l17.x - l5.x))

        return GestureResult(
            state=GestureState.TRACKING_HAND,
            delta_x=0.0,
            delta_y=0.0,
            delta_scale=0.0,
            just_activated=False,
            just_released=just_released,
            center_x=cx,
            center_y=cy,
            pinch_distance=pinch_dist,
            is_pinching=False,
            release_counter=self._release_counter,
            max_release_frames=self._max_release_frames,
            roll_angle=roll,
        )

    def _handle_grabbing(self, data: LandmarkData, pinch_dist: float) -> GestureResult:
        just_activated = (self._prev_state == GestureState.TRACKING_HAND or self._prev_state == GestureState.IDLE)
        self._state = GestureState.GRABBING
        
        thumb = data.get(4)
        index = data.get(8)
        cx = (thumb.x + index.x) / 2.0
        cy = (thumb.y + index.y) / 2.0

        # Roll calculation using L5 (Index MCP) and L17 (Pinky MCP)
        l5 = data.get(5)
        l17 = data.get(17)
        roll = math.degrees(math.atan2(l17.y - l5.y, l17.x - l5.x))

        return GestureResult(
            state=GestureState.GRABBING,
            delta_x=0.0,
            delta_y=0.0,
            delta_scale=0.0,
            just_activated=just_activated,
            just_released=False,
            center_x=cx,
            center_y=cy,
            pinch_distance=pinch_dist,
            is_pinching=True,
            release_counter=self._release_counter,
            max_release_frames=self._max_release_frames,
            roll_angle=roll,
        )

    def _transition_to_idle(self) -> GestureResult:
        """
        Transition the FSM to IDLE and clear all anchor state.

        Returns GestureResult with just_released=True in the first IDLE
        frame after FIST_ACTIVE or OPEN_HAND_ACTIVE.
        """
        just_released = (
            self._prev_state == GestureState.FIST_ACTIVE or 
            self._prev_state == GestureState.OPEN_HAND_ACTIVE or
            self._prev_state == GestureState.GRABBING
        )
        self._state = GestureState.IDLE
        self._anchor_vector = None
        self._anchor_scale = None
        self._is_pinching = False
        self._release_counter = 0

        if just_released:
            logger.debug("Gesture RELEASED — anchors cleared, transitioning to IDLE.")

        return GestureResult(
            state=GestureState.IDLE,
            delta_x=0.0,
            delta_y=0.0,
            delta_scale=0.0,
            just_activated=False,
            just_released=just_released,
            orientation_vector=None,
            anchor_vector=None,
            center_x=0.0,
            center_y=0.0,
        )

    # ------------------------------------------------------------------
    # Private: Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_orientation_vector(data: LandmarkData) -> np.ndarray:
        """
        Compute the hand orientation vector using the rigid dorsal triangle.

        Triangle vertices:
          Wrist [0]      — proximal anchor, maximally stable under motion
          Index MCP [5]  — radial metacarpal head
          Pinky MCP [17] — ulnar metacarpal head

        Orientation vector:
          V = midpoint(Index_MCP, Pinky_MCP) − Wrist
            = midpoint(L5, L17) − L0

        Averaging L5 and L17 produces the hand centroid axis, which is:
          • More stable than the single-landmark L9−L0 axis (v2).
          • Fully visible even under partial fist occlusion.
          • Encodes both Yaw (V.x) and Pitch (V.y) faithfully.

        Returns
        -------
        np.ndarray, shape (2,)
            (x_component, y_component) in MediaPipe normalised units.
        """
        wrist      = data.get(0).as_2d_array()    # Landmark 0:  WRIST
        index_mcp  = data.get(5).as_2d_array()    # Landmark 5:  INDEX_MCP
        pinky_mcp  = data.get(17).as_2d_array()   # Landmark 17: PINKY_MCP
        centroid   = (index_mcp + pinky_mcp) * 0.5
        return centroid - wrist

    @staticmethod
    def _compute_fist_scale(data: LandmarkData) -> float:
        """
        Compute the normalised 2-D fist scale as the Euclidean distance
        between Wrist (L0) and Middle MCP (L9).

        This "scale" encodes the apparent size of the fist, which correlates
        with physical distance from the camera:
          • Hand closer  → larger scale value → Zoom In signal
          • Hand farther → smaller scale value → Zoom Out signal

        Middle MCP (L9) is chosen because:
          • It sits at the dorsal centre of the metacarpus.
          • Its depth is highly correlated with overall hand distance.
          • It remains visible and well-tracked even during fist formation.

        Returns
        -------
        float
            Euclidean distance in normalised image-space units.
        """
        wrist      = data.get(0).as_2d_array()   # Landmark 0: WRIST
        middle_mcp = data.get(9).as_2d_array()   # Landmark 9: MIDDLE_MCP
        diff = middle_mcp - wrist
        return float(math.hypot(diff[0], diff[1]))
