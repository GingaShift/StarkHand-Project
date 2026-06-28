"""
stark-interaction-engine — FistDetector  (V2 Fusion)
======================================================
Dedicated, high-robustness fist detector for ``main_fusion_v2.py``.

Completely independent of ``GestureDetector`` (v3) which remains the
reference for ``main.py`` and the cube debug mode.

Design Goals
------------
• **Natural feel** — the poing fermé acts as a clear ON/OFF switch.
  Open hand = nothing.  Closed fist = Fusion 360 control.
• **Asymmetric hysteresis** — entering FIST requires sustained high
  confidence (strict entry); exiting requires sustained low confidence
  (lenient exit with sticky release).  No flickering at the boundary.
• **Confidence score** — a continuous [0, 1] signal derived from all
  four finger curl ratios, independent of fixed threshold tuning.
• **Multi-frame anti-flickering** — state only changes after N
  consecutive confirming frames (configurable in config.py).
• **Roll disabled** — roll (Z-axis) is not computed here; Position
  Mapping V2 does not use it.

FSM States
----------
  OPEN   → hand visible, confidence below entry threshold
  FIST   → closed fist confirmed for FIST_CONFIRM_FRAMES frames
  LOST   → no hand visible (landmark_data is None)

Confidence Metric
-----------------
For each of the four non-thumb fingers, we compute:
    curl_ratio_i = dist(TIP_i, MCP_i) / knuckle_width

where knuckle_width = dist(L5, L17) normalises against hand size.

The per-finger score is: score_i = 1 - clamp(curl_ratio_i / scale, 0, 1)
    • score = 1.0  → finger fully curled into palm  (fist)
    • score = 0.0  → finger fully extended           (open)

Final confidence = geometric mean of the four finger scores × thumb bonus.
  geometric mean: punishes any one uncurled finger heavily, which avoids
  false positives from partial fists (3 fingers in + 1 out).

Thumb bonus:
    thumb_dist = dist(L4, L5) / knuckle_width
    thumb_score = 1 - clamp(thumb_dist / scale, 0, 1)
  Applied as: confidence *= (0.7 + 0.3 * thumb_score)
  (thumb has 30% weight rather than equal weight, since thumb position
  is noisier and varies across individuals' grip styles)

Hysteresis
----------
  Enter FIST : confidence >= FIST_ENTER_CONFIDENCE for FIST_CONFIRM_FRAMES
               consecutive frames.
  Exit  FIST : confidence <  FIST_EXIT_CONFIDENCE  for FIST_RELEASE_FRAMES
               consecutive frames.

  FIST_ENTER_CONFIDENCE (0.65) > FIST_EXIT_CONFIDENCE (0.40) creates a
  deadband: a confidence in [0.40, 0.65] neither increments the entry
  counter nor the exit counter → current state is held → zero flicker.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from utils.config import (
    FIST_CONFIRM_FRAMES,
    FIST_ENTER_CONFIDENCE,
    FIST_EXIT_CONFIDENCE,
    FIST_RELEASE_FRAMES,
)
from vision.hand_tracker import LandmarkData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State & result types
# ---------------------------------------------------------------------------

class FistState(Enum):
    """Three-state FSM for the fist detector."""
    OPEN  = auto()   # Hand visible, not fist (no Fusion control)
    FIST  = auto()   # Closed fist confirmed (Fusion control active)
    LOST  = auto()   # No hand detected (Fusion control stops)


@dataclass
class FistResult:
    """
    Output of a single ``FistDetector.update()`` call.

    Attributes
    ----------
    state : FistState
        Current FSM state.
    confidence : float
        Geometric-mean fist-confidence score in [0.0, 1.0].
        1.0 = perfect closed fist.  0.0 = fully open hand or no hand.
    confirm_frames : int
        Number of consecutive frames currently confirming the PENDING
        entry into FIST state.  Counts from 0 up to FIST_CONFIRM_FRAMES.
        Useful for a progress indicator in the HUD.
    release_frames : int
        Number of consecutive frames confirming the PENDING exit from
        FIST state.  Counts from 0 up to FIST_RELEASE_FRAMES.
    just_activated : bool
        True ONLY on the single frame where state transitions OPEN/LOST → FIST.
    just_released : bool
        True ONLY on the single frame where state transitions FIST → OPEN/LOST.
    """
    state          : FistState = FistState.LOST
    confidence     : float     = 0.0
    confirm_frames : int       = 0
    release_frames : int       = 0
    just_activated : bool      = False
    just_released  : bool      = False


# ---------------------------------------------------------------------------
# Landmark index constants (MediaPipe spec)
# ---------------------------------------------------------------------------

_WRIST      = 0
_THUMB_TIP  = 4
_INDEX_MCP  = 5
_INDEX_TIP  = 8
_MIDDLE_MCP = 9
_MIDDLE_TIP = 12
_RING_MCP   = 13
_RING_TIP   = 16
_PINKY_MCP  = 17
_PINKY_TIP  = 20

# (TIP, MCP) pairs for the four non-thumb fingers
_FINGER_PAIRS = [
    (_INDEX_TIP,  _INDEX_MCP),   # Index
    (_MIDDLE_TIP, _MIDDLE_MCP),  # Middle
    (_RING_TIP,   _RING_MCP),    # Ring
    (_PINKY_TIP,  _PINKY_MCP),   # Pinky
]

# Normalisation scale: curl_ratio = dist(TIP,MCP) / (knuckle_width * SCALE)
# SCALE is tuned so that a fully-open finger gives a ratio ≥ 1 and a
# fully-curled finger gives a ratio < 0.5.
_CURL_SCALE: float = 0.75


# ---------------------------------------------------------------------------
# FistDetector FSM
# ---------------------------------------------------------------------------

class FistDetector:
    """
    Stateful fist-gesture detector with confidence scoring and hysteresis.

    Usage
    -----
    ::

        detector = FistDetector()

        # In the main loop:
        result = detector.update(landmark_data)   # landmark_data may be None

        if result.just_activated:
            controller.start()
        elif result.state == FistState.FIST:
            controller.move(dx, dy)
        elif result.just_released:
            controller.stop()

    State machine
    -------------
    Transitions are gated by multi-frame counters:

        LOST / OPEN ─(conf ≥ ENTER for CONFIRM frames)──▶ FIST
        FIST        ─(conf < EXIT  for RELEASE frames)──▶ OPEN / LOST
        any         ─(no landmarks)──────────────────────▶ LOST
    """

    def __init__(self) -> None:
        self._state      : FistState = FistState.LOST
        self._prev_state : FistState = FistState.LOST

        # Entry counter: incremented each frame where conf >= FIST_ENTER_CONFIDENCE
        self._confirm_counter: int = 0

        # Exit counter: incremented each frame where conf < FIST_EXIT_CONFIDENCE
        self._release_counter: int = 0

        logger.info(
            "FistDetector V2 initialised — enter=%.2f (×%d frames), "
            "exit=%.2f (×%d frames).",
            FIST_ENTER_CONFIDENCE, FIST_CONFIRM_FRAMES,
            FIST_EXIT_CONFIDENCE,  FIST_RELEASE_FRAMES,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> FistState:
        return self._state

    def update(self, data: Optional[LandmarkData]) -> FistResult:
        """
        Process one frame of landmark data and return a FistResult.

        Parameters
        ----------
        data : LandmarkData | None
            Pass None when no hand is detected.

        Returns
        -------
        FistResult
            Current state, confidence, counters, and transition flags.
        """
        self._prev_state = self._state

        # ── No hand detected ─────────────────────────────────────────────
        if data is None or len(data.landmarks) < 21:
            return self._handle_lost()

        # ── Compute confidence ───────────────────────────────────────────
        confidence = self._compute_confidence(data)

        # ── FSM transition logic ─────────────────────────────────────────
        if self._state == FistState.FIST:
            return self._update_fist(confidence)
        else:
            return self._update_not_fist(confidence)

    def reset(self) -> None:
        """Hard-reset to LOST state.  Call on focus loss or emergency release."""
        self._state           = FistState.LOST
        self._prev_state      = FistState.LOST
        self._confirm_counter = 0
        self._release_counter = 0
        logger.info("FistDetector reset to LOST.")

    # ------------------------------------------------------------------
    # Private: confidence computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_confidence(data: LandmarkData) -> float:
        """
        Compute a [0, 1] fist-confidence score from landmark geometry.

        Algorithm
        ---------
        1. knuckle_width = dist2D(INDEX_MCP L5, PINKY_MCP L17)
           Used as a hand-size normaliser (invariant to distance from camera).

        2. For each of the 4 non-thumb fingers:
               curl_ratio = dist2D(TIP, MCP) / (knuckle_width × CURL_SCALE)
               finger_score = 1 - clamp(curl_ratio, 0, 1)
           → score = 1.0 when TIP is very close to MCP (fully curled)
           → score = 0.0 when TIP is far from MCP   (fully extended)

        3. confidence_raw = geometric_mean(finger_scores)
           Geometric mean strongly penalises any single extended finger.

        4. Thumb modulation (30% weight):
               thumb_ratio = dist2D(L4, L5) / (knuckle_width × CURL_SCALE)
               thumb_score = 1 - clamp(thumb_ratio, 0, 1)
               confidence = confidence_raw × (0.70 + 0.30 × thumb_score)

        Returns
        -------
        float in [0.0, 1.0]
        """
        # Step 1 — normalise by knuckle width
        knuckle_w = data.euclidean_distance(_INDEX_MCP, _PINKY_MCP)
        if knuckle_w < 1e-6:
            return 0.0   # degenerate frame (hand too small / occluded)

        norm = knuckle_w * _CURL_SCALE

        # Step 2 — per-finger curl scores
        product = 1.0
        for tip_idx, mcp_idx in _FINGER_PAIRS:
            curl_dist  = data.euclidean_distance(tip_idx, mcp_idx)
            curl_ratio = curl_dist / norm
            score_i    = 1.0 - min(curl_ratio, 1.0)
            product   *= score_i

        # Step 3 — geometric mean (4th root of product)
        confidence_raw = product ** 0.25

        # Step 4 — thumb modulation
        thumb_dist  = data.euclidean_distance(_THUMB_TIP, _INDEX_MCP)
        thumb_ratio = thumb_dist / norm
        thumb_score = 1.0 - min(thumb_ratio, 1.0)
        confidence  = confidence_raw * (0.70 + 0.30 * thumb_score)

        return float(min(confidence, 1.0))

    # ------------------------------------------------------------------
    # Private: FSM updates
    # ------------------------------------------------------------------

    def _handle_lost(self) -> FistResult:
        """Hand disappeared — force-transition to LOST immediately."""
        just_released = (self._prev_state == FistState.FIST)
        self._state           = FistState.LOST
        self._confirm_counter = 0
        self._release_counter = 0

        if just_released:
            logger.debug("FistDetector: FIST → LOST (hand lost).")

        return FistResult(
            state          = FistState.LOST,
            confidence     = 0.0,
            confirm_frames = 0,
            release_frames = 0,
            just_activated = False,
            just_released  = just_released,
        )

    def _update_not_fist(self, confidence: float) -> FistResult:
        """
        FSM update when current state is OPEN or LOST.
        Counts confirming frames; transitions to FIST when threshold met.
        """
        just_activated = False

        if confidence >= FIST_ENTER_CONFIDENCE:
            self._confirm_counter += 1
            self._release_counter  = 0   # reset exit counter (not in FIST anyway)

            if self._confirm_counter >= FIST_CONFIRM_FRAMES:
                # Threshold reached → FIST activated
                self._state           = FistState.FIST
                self._confirm_counter = FIST_CONFIRM_FRAMES  # cap display value
                self._release_counter = 0
                just_activated        = True
                logger.debug(
                    "FistDetector: → FIST  (conf=%.2f, frames=%d).",
                    confidence, FIST_CONFIRM_FRAMES,
                )
        else:
            # Below entry threshold — keep counting down or stay at 0
            self._confirm_counter = max(0, self._confirm_counter - 1)
            self._state = FistState.OPEN if confidence > 0.0 else FistState.LOST

        return FistResult(
            state          = self._state,
            confidence     = confidence,
            confirm_frames = self._confirm_counter,
            release_frames = 0,
            just_activated = just_activated,
            just_released  = False,
        )

    def _update_fist(self, confidence: float) -> FistResult:
        """
        FSM update when current state is FIST.
        Counts releasing frames; transitions away when threshold met.
        """
        just_released = False

        if confidence < FIST_EXIT_CONFIDENCE:
            self._release_counter += 1
            self._confirm_counter  = 0   # reset entry counter

            if self._release_counter >= FIST_RELEASE_FRAMES:
                # Exit confirmed
                self._state           = FistState.OPEN
                self._confirm_counter = 0
                self._release_counter = 0
                just_released         = True
                logger.debug(
                    "FistDetector: FIST → OPEN  (conf=%.2f, frames=%d).",
                    confidence, FIST_RELEASE_FRAMES,
                )
        elif confidence >= FIST_ENTER_CONFIDENCE:
            # Clearly a fist — reset exit counter
            self._release_counter = 0
        # else: confidence in [EXIT, ENTER] deadband → hold state, no counter change

        return FistResult(
            state          = self._state,
            confidence     = confidence,
            confirm_frames = self._confirm_counter,
            release_frames = self._release_counter,
            just_activated = False,
            just_released  = just_released,
        )
