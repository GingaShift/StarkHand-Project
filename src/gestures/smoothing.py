"""
starkhand-lab — Signal Smoothing Module (v2 — Adaptive High-Smoothing)
========================================================================
Provides EMA-based filters optimised for two distinct signal classes:

  1. **General EMAFilter** — unchanged baseline filter for position signals.

  2. **AngularDeadZoneSmoother** — NEW adaptive filter for rotation deltas.
     Combines a tightened α=0.1 EMA with a 2° hard dead-zone to eliminate
     human micro-tremors and landmark jitter from the orbit control signal.

  3. **DeltaSmoother** — convenience 2-D wrapper, updated to use rotation
     alpha internally.

Physics Background — Why Two Different Alphas?
----------------------------------------------
Human voluntary hand motion spans 0-5 Hz.
Human involuntary micro-tremor spans 3-12 Hz (physiological tremor).
At 30 fps the Nyquist limit is 15 Hz.

EMA is a first-order low-pass filter with:
    f_c = α · fps / (2π)

  • α = 0.2  → f_c ≈ 0.95 Hz  (cuts most tremor, some voluntary motion lost)
  • α = 0.1  → f_c ≈ 0.48 Hz  (aggressively suppresses tremor, preserves
                                intentional slow rotation well)

For ROTATION deltas we want α = 0.1 because:
  • The absolute anchoring model turns angular deviation into a velocity
    (mouse movement per frame is proportional to the current deviation).
  • Even tiny tremor-induced noise at ~5 Hz creates visible orbit jitter.
  • Voluntary rotation at 0.5-2 Hz is well within the 0.48 Hz passband.

Dead-Zone Mathematics
---------------------
The 2° dead-zone is applied BEFORE EMA smoothing via the linear subtraction
method (also called "dead-band with slope continuation"):

  If |θ| < θ_dead:
      output_raw = 0

  Else:
      output_raw = θ - sign(θ) · θ_dead   ← shift the signal down by dead-zone
                                              so it starts from 0 at boundary

This prevents a discontinuous jump at the threshold and ensures perfectly
zero output when the hand is near the anchor.

The EMA then receives either 0 (in dead-zone) or the shifted signal.  When
the signal enters the dead-zone, the EMA receives 0 each frame and its state
decays exponentially toward 0 — providing smooth deceleration rather than a
hard stop.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np

from utils.config import (
    DEAD_ZONE_DEGREES,
    NORM_TO_DEGREES_SCALE,
    ROTATION_SMOOTHING_ALPHA,
    SMOOTHING_ALPHA,
)

logger = logging.getLogger(__name__)

# Type alias for values the smoother can handle
Smoothable = Union[float, np.ndarray]


# ---------------------------------------------------------------------------
# Base EMA Filter (unchanged, general-purpose)
# ---------------------------------------------------------------------------

class EMAFilter:
    """
    Scalar or vector Exponential Moving Average filter.

    Supports filtering of:
      • Single float values  (e.g., a single delta_x component)
      • NumPy arrays         (e.g., a (2,) vector of [dx, dy] deltas)

    The filter is **stateful** — the previous smoothed value is stored
    internally and updated on every call to ``update()``.

    Parameters
    ----------
    alpha : float
        Blending factor α ∈ (0, 1].  Defaults to ``SMOOTHING_ALPHA`` from
        the project config.

    Examples
    --------
    ::

        f = EMAFilter(alpha=0.2)
        smooth_val = f.update(raw_sensor_reading)   # first call seeds state
        smooth_val = f.update(new_reading)           # subsequent calls blend
        f.reset()                                    # clear on gesture end
    """

    def __init__(self, alpha: float = SMOOTHING_ALPHA) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha: float = alpha
        self._state: Optional[Smoothable] = None   # Filter memory (X_s(t-1))

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def update(self, value: Smoothable) -> Smoothable:
        """
        Apply one EMA step and return the smoothed value.

        On the **first call** after initialisation or reset, the filter is
        seeded with the raw value (no blending), ensuring zero initial lag.

        Parameters
        ----------
        value : float | np.ndarray
            New raw measurement to incorporate.

        Returns
        -------
        float | np.ndarray
            Smoothed value of the same type and shape as ``value``.
        """
        if self._state is None:
            # Seed the filter — no blending on the very first data point
            self._state = value
            return value

        # EMA formula: X_s(t) = α · X(t) + (1 − α) · X_s(t-1)
        self._state = self.alpha * value + (1.0 - self.alpha) * self._state
        return self._state

    def reset(self) -> None:
        """
        Clear the filter's internal state.

        Call this when a gesture ends so that the filter re-seeds cleanly
        at the start of the next gesture instead of blending in stale history.
        """
        self._state = None
        logger.debug("EMAFilter reset.")

    @property
    def state(self) -> Optional[Smoothable]:
        """Read-only access to the current filter state (X_s(t-1))."""
        return self._state

    def __repr__(self) -> str:
        return f"EMAFilter(alpha={self.alpha}, state={self._state})"


# ---------------------------------------------------------------------------
# Angular Dead-Zone Smoother — core new filter for rotation signals
# ---------------------------------------------------------------------------

class AngularDeadZoneSmoother:
    """
    Single-axis adaptive smoother for angular rotation deltas.

    Combines two mechanisms:
      1. **2° Hard Dead-Zone** — gates near-zero signals to absolute zero,
         eliminating floating drift from micro-tremor and landmark noise.
      2. **α=0.1 EMA** — applies aggressive low-pass smoothing AFTER the
         dead-zone to remove remaining high-frequency jitter.

    When the signal is inside the dead-zone, the EMA receives 0 each frame
    and its state smoothly decays to zero (exponential deceleration),
    providing a natural, physics-like stopping behaviour rather than
    a hard cut-off.

    Parameters
    ----------
    alpha : float
        EMA blending factor.  Defaults to ROTATION_SMOOTHING_ALPHA (0.1).
    dead_zone_degrees : float
        Angular dead-zone half-width in degrees.  Defaults to DEAD_ZONE_DEGREES (2.0°).
    norm_to_degrees_scale : float
        Conversion factor from normalised units to degrees.
        Defaults to NORM_TO_DEGREES_SCALE (90.0).

    Signal Pipeline (per frame)
    ---------------------------
    raw_normalised → [× scale → degrees] → [dead-zone gate] → [EMA] → smoothed_degrees
    """

    def __init__(
        self,
        alpha: float = ROTATION_SMOOTHING_ALPHA,
        dead_zone_degrees: float = DEAD_ZONE_DEGREES,
        norm_to_degrees_scale: float = NORM_TO_DEGREES_SCALE,
    ) -> None:
        self._ema = EMAFilter(alpha=alpha)
        self.dead_zone_degrees:    float = dead_zone_degrees
        self.norm_to_degrees_scale: float = norm_to_degrees_scale

    def update(self, normalised_delta: float) -> float:
        """
        Process one frame's normalised angular delta and return the
        smoothed degree-valued output.

        Parameters
        ----------
        normalised_delta : float
            Raw absolute angular deviation in normalised image-space units.
            Typically the (x or y) component of (V_current − V_anchor).

        Returns
        -------
        float
            Smoothed angular deviation in degrees, with dead-zone applied.
            Returns ≈ 0.0 when the signal is inside the dead-zone.

        Algorithm
        ---------
        Step 1 — Unit conversion:
            θ_deg = normalised_delta × norm_to_degrees_scale
            (converts MediaPipe normalised units to approximate degrees)

        Step 2 — Dead-zone gate with slope continuation:
            If |θ_deg| < dead_zone_degrees:
                feed_to_ema = 0.0         ← gate: in dead-zone → decay to 0
            Else:
                sign = ±1
                feed_to_ema = θ_deg − sign × dead_zone_degrees
                (subtracts dead-zone offset so signal starts from 0 at boundary,
                 preventing a jump discontinuity when crossing the threshold)

        Step 3 — EMA smoothing:
            output = EMA(feed_to_ema)
        """
        # Step 1 — Convert to degrees
        theta_deg = normalised_delta * self.norm_to_degrees_scale

        # Step 2 — Dead-zone gate with slope continuation
        if abs(theta_deg) < self.dead_zone_degrees:
            # In dead-zone: feed 0 into EMA so it decays smoothly toward zero.
            # This produces natural deceleration rather than a hard stop.
            feed = 0.0
        else:
            # Outside dead-zone: subtract the dead-zone offset to avoid a
            # discontinuous jump at the threshold boundary.
            sign = 1.0 if theta_deg > 0.0 else -1.0
            feed = theta_deg - sign * self.dead_zone_degrees

        # Step 3 — EMA with α = 0.1 (tight anti-tremor filter)
        return float(self._ema.update(feed))

    def reset(self) -> None:
        """
        Reset the internal EMA state.

        Call on gesture end so the next gesture starts with a clean filter
        (no stale rotational momentum carried over).
        """
        self._ema.reset()
        logger.debug("AngularDeadZoneSmoother reset.")

    @property
    def smoothed_state(self) -> Optional[float]:
        """Current EMA state in degrees (None before first update)."""
        return float(self._ema.state) if self._ema.state is not None else None

    def __repr__(self) -> str:
        return (
            f"AngularDeadZoneSmoother("
            f"alpha={self._ema.alpha}, "
            f"dead_zone={self.dead_zone_degrees}°, "
            f"state={self.smoothed_state})"
        )


# ---------------------------------------------------------------------------
# Rotation Delta Smoother — 2-D wrapper for (Yaw, Pitch) pairs
# ---------------------------------------------------------------------------

class RotationDeltaSmoother:
    """
    Two-channel smoother for (delta_x, delta_y) absolute rotation deviations.

    Internally manages two independent ``AngularDeadZoneSmoother`` instances
    for the horizontal (Yaw) and vertical (Pitch) axes.

    This is the primary smoother used by ``CameraController.on_grab_move()``.

    Returns smoothed values in **degrees**, which the controller then maps
    to pixel-space mouse movement via ORIENTATION_SENSITIVITY.
    """

    def __init__(
        self,
        alpha: float = ROTATION_SMOOTHING_ALPHA,
        dead_zone_degrees: float = DEAD_ZONE_DEGREES,
        norm_to_degrees_scale: float = NORM_TO_DEGREES_SCALE,
    ) -> None:
        self._yaw_filter   = AngularDeadZoneSmoother(alpha, dead_zone_degrees, norm_to_degrees_scale)
        self._pitch_filter = AngularDeadZoneSmoother(alpha, dead_zone_degrees, norm_to_degrees_scale)

    def smooth(
        self, delta_x: float, delta_y: float
    ) -> tuple[float, float]:
        """
        Smooth a 2-D absolute rotation delta (normalised units) and return
        the filtered (yaw_deg, pitch_deg) pair.

        Parameters
        ----------
        delta_x : float
            Absolute deviation in orientation vector X (Yaw proxy).
            Normalised units: V_current.x − V_anchor.x
        delta_y : float
            Absolute deviation in orientation vector Y (Pitch proxy).
            Normalised units: V_current.y − V_anchor.y

        Returns
        -------
        tuple[float, float]
            (smooth_yaw_deg, smooth_pitch_deg) after dead-zone + EMA filtering.
            Both channels are in degrees.
            Values ≈ 0.0 when hand is within 2° of anchor orientation.
        """
        smooth_yaw   = self._yaw_filter.update(delta_x)
        smooth_pitch = self._pitch_filter.update(delta_y)
        return smooth_yaw, smooth_pitch

    def reset(self) -> None:
        """Reset both axis filters.  Call on gesture end."""
        self._yaw_filter.reset()
        self._pitch_filter.reset()
        logger.debug("RotationDeltaSmoother reset.")

    def __repr__(self) -> str:
        return (
            f"RotationDeltaSmoother("
            f"yaw={self._yaw_filter}, pitch={self._pitch_filter})"
        )


# ---------------------------------------------------------------------------
# Legacy DeltaSmoother — kept for compatibility (non-rotation signals)
# ---------------------------------------------------------------------------

class DeltaSmoother:
    """
    General-purpose 2-D EMA smoother for non-rotation signals.

    Retained for backwards compatibility and use in non-angular channels
    (e.g., cursor position signals, zoom accumulation).  For rotation deltas,
    use ``RotationDeltaSmoother`` instead.
    """

    def __init__(self, alpha: float = SMOOTHING_ALPHA) -> None:
        self._x_filter = EMAFilter(alpha=alpha)
        self._y_filter = EMAFilter(alpha=alpha)

    def smooth(self, dx: float, dy: float) -> tuple[float, float]:
        """Smooth a raw 2-D delta and return the filtered (dx, dy) pair."""
        return float(self._x_filter.update(dx)), float(self._y_filter.update(dy))

    def reset(self) -> None:
        """Reset both internal EMA filters (call on gesture end)."""
        self._x_filter.reset()
        self._y_filter.reset()
        logger.debug("DeltaSmoother reset.")

    def __repr__(self) -> str:
        return (
            f"DeltaSmoother(x_filter={self._x_filter}, "
            f"y_filter={self._y_filter})"
        )
