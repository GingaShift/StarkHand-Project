"""
stark-interaction-engine — Adaptive Position Filter  (V2 Fusion)
=================================================================
Applies adaptive EMA smoothing to the hand (x, y) position signal
before it enters the dead-zone → pixel-delta computation.

Why Adaptive EMA?
-----------------
Fixed-alpha EMA forces a trade-off:
  • Low α (heavy smoothing) → stable at rest, laggy on fast moves
  • High α (light smoothing) → responsive, noisy when still

Adaptive EMA solves this by varying α as a function of the instantaneous
hand speed:
  • SLOW hand (speed < SPEED_SLOW) → α = ALPHA_SLOW (heavy smoothing)
    Near-zero speed → near-zero signal → Fusion camera stops perfectly.
  • FAST hand (speed > SPEED_FAST) → α = ALPHA_FAST (light smoothing)
    Intentional movement → responsive, natural feel.
  • Intermediate speed → α linearly interpolated between the two extremes.

This gives the user the feel of a high-quality, premium control device:
steady at rest, alive when moving.

Signal Pipeline
---------------
raw (x, y) → [adaptive EMA] → smoothed (x, y)
    → dead-zone → effective (x, y) → pixel delta → moveRel

The dead-zone and pixel-delta steps are NOT in this module; they remain
in ``main_fusion_v2.py`` (_apply_dead_zone / _compute_pixel_delta) for
clarity and testability.

Parameters (from config.py)
---------------------------
FUSION_POS_ALPHA_SLOW : float = 0.12   (heavy smoothing, slow motion)
FUSION_POS_ALPHA_FAST : float = 0.35   (light smoothing, fast motion)
FUSION_POS_SPEED_SLOW : float = 0.03   (units/frame, normalised coords)
FUSION_POS_SPEED_FAST : float = 0.12
"""

from __future__ import annotations

import logging
import math
from typing import Optional

from utils.config import (
    FUSION_POS_ALPHA_FAST,
    FUSION_POS_ALPHA_SLOW,
    FUSION_POS_SPEED_FAST,
    FUSION_POS_SPEED_SLOW,
)

logger = logging.getLogger(__name__)


class PositionFilter:
    """
    Adaptive EMA filter for 2-D hand position (x, y).

    Usage
    -----
    ::

        filt = PositionFilter()
        sx, sy = filt.update(raw_x, raw_y)   # call every frame
        filt.reset()                           # call on gesture end / hand lost

    The filter is fully stateful.  ``reset()`` clears the internal EMA
    state so the next gesture seeds cleanly (no stale momentum).

    Parameters
    ----------
    alpha_slow : float
        EMA α for slow hand motion.  Default from config.
    alpha_fast : float
        EMA α for fast hand motion.  Default from config.
    speed_slow : float
        Speed threshold below which alpha_slow is applied (norm units/frame).
    speed_fast : float
        Speed threshold above which alpha_fast is applied.
    """

    def __init__(
        self,
        alpha_slow: float = FUSION_POS_ALPHA_SLOW,
        alpha_fast: float = FUSION_POS_ALPHA_FAST,
        speed_slow: float = FUSION_POS_SPEED_SLOW,
        speed_fast: float = FUSION_POS_SPEED_FAST,
    ) -> None:
        self._alpha_slow = alpha_slow
        self._alpha_fast = alpha_fast
        self._speed_slow = speed_slow
        self._speed_fast = max(speed_fast, speed_slow + 1e-6)  # guard div-by-zero

        # EMA state — None until first update after init / reset
        self._sx: Optional[float] = None
        self._sy: Optional[float] = None

        logger.info(
            "PositionFilter initialised — α=[%.2f..%.2f]  speed=[%.3f..%.3f].",
            alpha_slow, alpha_fast, speed_slow, speed_fast,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        """
        Apply one step of adaptive EMA and return the smoothed (x, y).

        On the first call after initialisation or reset, the filter is
        seeded directly with the raw value (zero lag at gesture start).

        Parameters
        ----------
        raw_x : float
            Raw hand X position in normalised coords [0, 1].
        raw_y : float
            Raw hand Y position in normalised coords [0, 1].

        Returns
        -------
        tuple[float, float]
            Smoothed (x, y) in the same coordinate space.
        """
        if self._sx is None:
            # First call — seed the filter (no blending)
            self._sx, self._sy = raw_x, raw_y
            return raw_x, raw_y

        # ── Compute instantaneous speed ───────────────────────────────
        dx = raw_x - self._sx
        dy = raw_y - self._sy
        speed = math.hypot(dx, dy)

        # ── Adaptive alpha ────────────────────────────────────────────
        alpha = self._interpolate_alpha(speed)

        # ── EMA step ──────────────────────────────────────────────────
        # X_s(t) = α · X(t) + (1 − α) · X_s(t−1)
        self._sx = alpha * raw_x + (1.0 - alpha) * self._sx
        self._sy = alpha * raw_y + (1.0 - alpha) * self._sy

        return self._sx, self._sy

    def reset(self) -> None:
        """
        Clear the filter state.

        Call this when the hand is lost or a gesture ends, so the next
        gesture starts with a clean seed (no residual momentum).
        """
        self._sx = None
        self._sy = None
        logger.debug("PositionFilter reset.")

    @property
    def is_seeded(self) -> bool:
        """True once the filter has received at least one update after reset."""
        return self._sx is not None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _interpolate_alpha(self, speed: float) -> float:
        """
        Return the EMA alpha for the given hand speed.

        Speed regions:
          speed ≤ SPEED_SLOW → alpha_slow  (maximum smoothing)
          speed ≥ SPEED_FAST → alpha_fast  (minimum smoothing)
          intermediate       → linear interpolation

        Parameters
        ----------
        speed : float
            Current hand speed in normalised units per frame.

        Returns
        -------
        float
            Blending factor α ∈ [alpha_slow, alpha_fast].
        """
        if speed <= self._speed_slow:
            return self._alpha_slow
        if speed >= self._speed_fast:
            return self._alpha_fast

        # Linear interpolation in the transition zone
        t = (speed - self._speed_slow) / (self._speed_fast - self._speed_slow)
        return self._alpha_slow + t * (self._alpha_fast - self._alpha_slow)
