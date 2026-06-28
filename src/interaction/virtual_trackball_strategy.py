"""
stark-interaction-engine — VirtualTrackballStrategy
====================================================
Projects the 2D hand position onto a virtual sphere during pinch grab,
then derives 3D rotation from the arc traced between consecutive frames.

Algorithm — Virtual Trackball (simplified)
------------------------------------------
The trackball metaphor imagines a sphere centered in the viewport.
When you grab (pinch) and drag, you rotate this sphere by the arc your
finger traces on its surface.

Step-by-step per frame during grab:

  1. Take the 2D hand position (x, y) in normalised frame space [0, 1].

  2. Re-centre it: map (0, 1) → (-1, +1) around the sphere centre (0.5, 0.5).
     p2d = (x - 0.5) / radius, (y - 0.5) / radius
     Clamp to [-1, 1] to stay within the virtual disc.

  3. Project onto the hemisphere surface (z ≥ 0):
     If |p2d| ≤ 1.0  (inside sphere)  → z = √(1 - |p2d|²)
     If |p2d| > 1.0  (outside sphere) → normalise to sphere surface (z = 0)
     Result: p3d — a unit vector on the sphere.

  4. Cross product gives the rotation axis:
     axis = p3d_prev × p3d_current

  5. Dot product gives the cosine of the rotation angle:
     cos_angle = clamp(p3d_prev · p3d_current, -1, 1)
     angle = arccos(cos_angle)

  6. Decompose axis into yaw/pitch/roll:
     yaw_delta   = axis[0] * angle * sensitivity
     pitch_delta = axis[1] * angle * sensitivity
     (roll is ignored — axis[2] is the in-plane spin component)

Sphere parameters (config)
--------------------------
  TRACKBALL_SPHERE_RADIUS = 0.4
    Radius of the virtual sphere in normalised frame units.
    Larger = less sensitive (more hand movement needed per degree of rotation).
    Smaller = more sensitive (small movements cause large rotations).

  TRACKBALL_SENSITIVITY = 150.0
    Multiplier from radians to degrees.

Grab semantics
--------------
Uses the same sticky pinch hysteresis as RelativeGrabStrategy for
consistency across strategies (PINCH_START / RELEASE thresholds).

This strategy is labelled Mode 3 in the HUD (key '3').
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from gestures.smoothing import EMAFilter
from interaction.interaction_strategy import InteractionStrategy
from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand
from utils.config import (
    PINCH_RELEASE_FRAMES_TOLERANCE,
    PINCH_RELEASE_THRESHOLD,
    PINCH_START_THRESHOLD,
    TRACKBALL_SENSITIVITY,
    TRACKBALL_SPHERE_RADIUS,
)

logger = logging.getLogger(__name__)


class VirtualTrackballStrategy(InteractionStrategy):
    """
    Virtual trackball interaction strategy.

    Projects hand position onto a sphere and derives 3D rotation from
    the arc traced between consecutive frames during pinch.
    """

    name: str = "Virtual Trackball"

    def __init__(self) -> None:
        # ── Grab state ───────────────────────────────────────────────────
        self._is_grabbing: bool = False
        self._prev_sphere_point: Optional[np.ndarray] = None

        # ── Sticky release ────────────────────────────────────────────────
        self._release_counter: int = 0
        self._max_release_frames: int = PINCH_RELEASE_FRAMES_TOLERANCE

        # ── Output smoothers ─────────────────────────────────────────────
        self._yaw_smoother   = EMAFilter(alpha=0.2)
        self._pitch_smoother = EMAFilter(alpha=0.2)

        logger.info("VirtualTrackballStrategy initialised.")

    def reset(self) -> None:
        """Reset all trackball state."""
        self._is_grabbing = False
        self._prev_sphere_point = None
        self._release_counter = 0
        self._yaw_smoother.reset()
        self._pitch_smoother.reset()
        logger.debug("VirtualTrackballStrategy reset.")

    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        """
        Compute rotation delta from trackball arc.

        Returns
        -------
        ManipulationCommand
            Rotation delta (yaw, pitch) during grab; idle otherwise.
        """
        if not hand_pose.is_detected:
            if self._is_grabbing:
                self._end_grab()
            return ManipulationCommand.idle(
                mode_name=self.name,
                debug={"state": "no_hand"},
            )

        pinch_dist = hand_pose.pinch_distance

        # ── Sticky grab FSM ──────────────────────────────────────────────
        if not self._is_grabbing:
            if pinch_dist < PINCH_START_THRESHOLD:
                self._start_grab(hand_pose)
        else:
            if pinch_dist > PINCH_RELEASE_THRESHOLD:
                self._release_counter += 1
                if self._release_counter >= self._max_release_frames:
                    self._end_grab()
                    return ManipulationCommand.idle(
                        mode_name=self.name,
                        debug={
                            "state":       "released",
                            "pinch_dist":  f"{pinch_dist:.3f}",
                        },
                    )
            else:
                self._release_counter = 0

        if not self._is_grabbing:
            return ManipulationCommand.idle(
                mode_name=self.name,
                debug={
                    "state":      "tracking",
                    "pinch_dist": f"{pinch_dist:.3f}",
                },
            )

        # ── Project current position onto virtual sphere ──────────────────
        current_point = self._project_to_sphere(hand_pose.x, hand_pose.y)

        if self._prev_sphere_point is None:
            # First grab frame — no delta yet
            self._prev_sphere_point = current_point
            return ManipulationCommand.idle(
                mode_name=self.name,
                debug={"state": "grab_init"},
            )

        # ── Compute rotation from arc p_prev → p_current ─────────────────
        yaw_delta, pitch_delta = self._compute_rotation_delta(
            self._prev_sphere_point, current_point
        )
        self._prev_sphere_point = current_point

        # Apply light EMA smoothing
        smooth_yaw   = float(self._yaw_smoother.update(yaw_delta))
        smooth_pitch = float(self._pitch_smoother.update(pitch_delta))

        # Sphere point as readable debug string
        p = current_point
        sphere_str = f"({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})"

        return ManipulationCommand.with_delta(
            yaw_delta=smooth_yaw,
            pitch_delta=smooth_pitch,
            roll_delta=0.0,
            mode_name=self.name,
            debug={
                "state":       "grabbing",
                "pinch_dist":  f"{pinch_dist:.3f}",
                "release_ctr": self._release_counter,
                "sphere_pt":   sphere_str,
                "yaw_Δ":       f"{smooth_yaw:.2f}°",
                "pitch_Δ":     f"{smooth_pitch:.2f}°",
            },
        )

    # ------------------------------------------------------------------
    # Private: geometry
    # ------------------------------------------------------------------

    def _project_to_sphere(self, x: float, y: float) -> np.ndarray:
        """
        Project a 2D normalised hand position onto the virtual hemisphere.

        Parameters
        ----------
        x, y : float
            Hand position in [0, 1] normalised frame space.

        Returns
        -------
        np.ndarray, shape (3,)
            Unit vector on the sphere surface (z ≥ 0 inside sphere,
            z ≈ 0 on the equator when outside radius).
        """
        # Re-centre and scale to sphere radius
        r = TRACKBALL_SPHERE_RADIUS
        px = (x - 0.5) / r
        py = (y - 0.5) / r  # Y grows downward in frame space

        sq = px * px + py * py

        if sq <= 1.0:
            # Inside sphere — project onto upper hemisphere
            pz = math.sqrt(1.0 - sq)
        else:
            # Outside sphere — project onto equatorial ring (normalise)
            mag = math.sqrt(sq)
            px /= mag
            py /= mag
            pz = 0.0

        return np.array([px, py, pz], dtype=np.float64)

    def _compute_rotation_delta(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
    ) -> tuple[float, float]:
        """
        Compute (yaw_delta, pitch_delta) from the arc p0 → p1 on the sphere.

        Axis of rotation: axis = p0 × p1  (cross product)
        Angle:            θ    = arccos(clamp(p0 · p1, -1, 1))

        Yaw delta   corresponds to axis[1] (horizontal rotation around Y).
        Pitch delta corresponds to axis[0] (vertical rotation around X).
        Both are scaled by TRACKBALL_SENSITIVITY.

        Parameters
        ----------
        p0, p1 : np.ndarray (3,)
            Consecutive unit sphere points.

        Returns
        -------
        tuple[float, float]
            (yaw_delta_degrees, pitch_delta_degrees)
        """
        # Rotation axis via cross product
        axis = np.cross(p0, p1)

        # Angle via dot product (clamped to avoid arccos domain errors)
        dot = float(np.dot(p0, p1))
        dot = max(-1.0, min(1.0, dot))
        angle = math.acos(dot)  # radians

        # Scale to degrees
        scale = math.degrees(angle) * TRACKBALL_SENSITIVITY

        # Decompose axis into yaw/pitch
        # axis[0] → horizontal (yaw)
        # axis[1] → vertical   (pitch)
        axis_len = float(np.linalg.norm(axis))
        if axis_len < 1e-9:
            return 0.0, 0.0

        axis_norm = axis / axis_len
        yaw_delta   = float(axis_norm[0]) * scale
        pitch_delta = float(axis_norm[1]) * scale

        return yaw_delta, pitch_delta

    # ------------------------------------------------------------------
    # Private: state management
    # ------------------------------------------------------------------

    def _start_grab(self, hand_pose: HandPose) -> None:
        self._is_grabbing = True
        self._prev_sphere_point = None  # Will be set on first update frame
        self._release_counter = 0
        self._yaw_smoother.reset()
        self._pitch_smoother.reset()
        logger.debug("VirtualTrackballStrategy: grab started.")

    def _end_grab(self) -> None:
        self._is_grabbing = False
        self._prev_sphere_point = None
        self._release_counter = 0
        self._yaw_smoother.reset()
        self._pitch_smoother.reset()
        logger.debug("VirtualTrackballStrategy: grab ended.")
