"""
stark-interaction-engine — RelativeGrabStrategy
================================================
Reproduces the V1.1 StarkHand debug cube behaviour with full sticky grab.

Algorithm
---------
This strategy implements a "relative grab" interaction model:

  TRACKING phase (hand visible, no pinch):
    • The hand is tracked in normalised frame space.
    • No transformation is emitted (object stays still).

  GRAB phase (pinch detected):
    • On grab start: the current hand position is recorded as an anchor (x₀, y₀).
    • Each subsequent frame: delta = (x - x₀, y - y₀).
    • Delta is scaled by CUBE_SENSITIVITY and smoothed via EMA.
    • ``rotation_delta`` is emitted — the object rotates incrementally.
    • On grab end: anchor is cleared; the object keeps its last rotation.

Sticky Grab (Hysteresis)
------------------------
To avoid accidental release from brief finger separations:

  • Grab activates when pinch_distance < PINCH_START_THRESHOLD.
  • Release only triggers after PINCH_RELEASE_FRAMES_TOLERANCE consecutive
    frames with pinch_distance > PINCH_RELEASE_THRESHOLD.
  • During tolerance countdown the grab stays active ("sticky").

This strategy manages its own sticky state internally from
``hand_pose.pinch_distance``, independently of ``hand_pose.pinch_active``.

Roll
----
Wrist roll (``hand_pose.roll_angle``) is tracked but intentionally NOT
applied to ``rotation_delta.roll`` by default, because roll was found to be
too noisy and unintuitive in direct interaction (per V1 testing).
Roll data is still emitted in the ``debug`` dict for future experimentation.

This strategy is labelled Mode 2 in the HUD (key '2').
"""

from __future__ import annotations

import logging

from gestures.smoothing import DeltaSmoother, EMAFilter
from interaction.interaction_strategy import InteractionStrategy
from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand
from utils.config import (
    CUBE_ROTATION_SMOOTHING_ALPHA,
    CUBE_SENSITIVITY,
    PINCH_RELEASE_FRAMES_TOLERANCE,
    PINCH_RELEASE_THRESHOLD,
    PINCH_START_THRESHOLD,
)

logger = logging.getLogger(__name__)


class RelativeGrabStrategy(InteractionStrategy):
    """
    Relative pinch grab with sticky hysteresis.

    Reproduces StarkHand V1.1 behaviour in a clean, isolated strategy.
    """

    name: str = "Relative Grab"

    def __init__(self) -> None:
        # ── Grab state ───────────────────────────────────────────────────
        self._is_grabbing: bool = False
        self._anchor_x: float = 0.0
        self._anchor_y: float = 0.0

        # ── Sticky release ────────────────────────────────────────────────
        self._release_counter: int = 0
        self._max_release_frames: int = PINCH_RELEASE_FRAMES_TOLERANCE

        # ── Accumulated rotation (base + current delta) ──────────────────
        self._base_yaw:   float = 0.0
        self._base_pitch: float = 0.0

        # Current smoothed absolute values
        self._current_yaw:   float = 0.0
        self._current_pitch: float = 0.0

        # ── Smoothers ────────────────────────────────────────────────────
        self._smoother     = DeltaSmoother(alpha=CUBE_ROTATION_SMOOTHING_ALPHA)
        self._roll_smoother = EMAFilter(alpha=0.15)

        # ── Per-frame delta tracking ──────────────────────────────────────
        self._prev_yaw:   float = 0.0
        self._prev_pitch: float = 0.0

        logger.info("RelativeGrabStrategy initialised.")

    def reset(self) -> None:
        """Reset all grab state and smoothers."""
        self._is_grabbing = False
        self._anchor_x = 0.0
        self._anchor_y = 0.0
        self._release_counter = 0
        self._base_yaw = 0.0
        self._base_pitch = 0.0
        self._current_yaw = 0.0
        self._current_pitch = 0.0
        self._prev_yaw = 0.0
        self._prev_pitch = 0.0
        self._smoother.reset()
        self._roll_smoother.reset()
        logger.debug("RelativeGrabStrategy reset.")

    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        """
        Process one frame and produce a rotation delta.

        Returns
        -------
        ManipulationCommand
            Delta rotation during grab; idle when tracking or absent.
        """
        if not hand_pose.is_detected:
            # Hand lost — end any active grab, freeze rotation
            if self._is_grabbing:
                self._end_grab()
            return ManipulationCommand.idle(
                mode_name=self.name,
                debug={"state": "no_hand", "release_ctr": self._release_counter},
            )

        pinch_dist = hand_pose.pinch_distance

        # ── Sticky grab FSM ──────────────────────────────────────────────
        if not self._is_grabbing:
            if pinch_dist < PINCH_START_THRESHOLD:
                self._start_grab(hand_pose)
        else:
            # Currently grabbing — check for release
            if pinch_dist > PINCH_RELEASE_THRESHOLD:
                self._release_counter += 1
                if self._release_counter >= self._max_release_frames:
                    self._end_grab()
                    # Return idle for this frame after ending
                    return ManipulationCommand.idle(
                        mode_name=self.name,
                        debug={
                            "state":       "released",
                            "pinch_dist":  f"{pinch_dist:.3f}",
                            "release_ctr": self._release_counter,
                        },
                    )
            else:
                # Pinch strong enough — reset tolerance counter
                self._release_counter = 0

        # ── Tracking (no grab) ────────────────────────────────────────────
        if not self._is_grabbing:
            return ManipulationCommand.idle(
                mode_name=self.name,
                debug={
                    "state":       "tracking",
                    "pinch_dist":  f"{pinch_dist:.3f}",
                    "release_ctr": self._release_counter,
                },
            )

        # ── Active grab — compute delta ───────────────────────────────────
        delta_x = hand_pose.x - self._anchor_x
        delta_y = hand_pose.y - self._anchor_y

        # Map relative movement to target rotation (absolute from base)
        target_yaw   = self._base_yaw   + (delta_x * CUBE_SENSITIVITY)
        target_pitch = self._base_pitch + (delta_y * CUBE_SENSITIVITY)

        # Apply EMA smoothing to the absolute value
        smooth_yaw, smooth_pitch = self._smoother.smooth(target_yaw, target_pitch)

        # Compute frame delta (smoothed current minus smoothed previous)
        yaw_delta   = smooth_yaw   - self._prev_yaw
        pitch_delta = smooth_pitch - self._prev_pitch

        self._current_yaw   = smooth_yaw
        self._current_pitch = smooth_pitch
        self._prev_yaw   = smooth_yaw
        self._prev_pitch = smooth_pitch

        return ManipulationCommand.with_delta(
            yaw_delta=yaw_delta,
            pitch_delta=pitch_delta,
            roll_delta=0.0,   # Roll excluded from delta (too noisy — see docstring)
            mode_name=self.name,
            debug={
                "state":       "grabbing",
                "pinch_dist":  f"{pinch_dist:.3f}",
                "release_ctr": self._release_counter,
                "delta_x":     f"{delta_x:.3f}",
                "delta_y":     f"{delta_y:.3f}",
                "roll_raw":    f"{hand_pose.roll_angle:.1f}°",
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _start_grab(self, hand_pose: HandPose) -> None:
        """Lock the anchor point and activate grab."""
        self._is_grabbing = True
        self._anchor_x = hand_pose.x
        self._anchor_y = hand_pose.y
        self._release_counter = 0
        self._smoother.reset()
        self._roll_smoother.reset()
        # Reset prev to current so first delta = 0
        self._prev_yaw   = self._base_yaw
        self._prev_pitch = self._base_pitch
        logger.debug(
            "RelativeGrabStrategy: grab started at (%.3f, %.3f)",
            hand_pose.x, hand_pose.y,
        )

    def _end_grab(self) -> None:
        """Release grab, save current rotation as new base."""
        self._is_grabbing = False
        self._base_yaw   = self._current_yaw
        self._base_pitch = self._current_pitch
        self._release_counter = 0
        self._smoother.reset()
        self._roll_smoother.reset()
        logger.debug(
            "RelativeGrabStrategy: grab ended, base locked at yaw=%.1f pitch=%.1f",
            self._base_yaw, self._base_pitch,
        )
