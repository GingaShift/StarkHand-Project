"""
stark-interaction-engine — PositionMappingStrategy  [GOLD STANDARD]
====================================================================
Reference interaction strategy for the Stark Interaction Engine HCI lab.

Design status: GOLD STANDARD
-----------------------------
After user testing, Position Mapping was identified as the most natural,
fluent and satisfying interaction mode.  It is now the reference baseline
against which all future strategies must be evaluated.

A new strategy is only considered an improvement if it is demonstrably
more pleasant, more intuitive OR more precise than Position Mapping.
Sophistication alone is not a criterion.

This philosophy is documented in docs/architecture.md (HCI Lab Philosophy).

Algorithm
---------
• When a hand is detected (regardless of pinch state):
    - Maps hand X position [0, 1] → Yaw   [-180°, +180°]
    - Maps hand Y position [0, 1] → Pitch [-90°,  +90°]
    - Emits ``rotation_absolute`` — object tracks hand each frame instantly.
    - No grab gesture required — tracking is always active.

• When no hand is detected:
    - Returns an idle command (rotation freezes at last value).

Why it works well
-----------------
• Zero cognitive load: no gesture to learn or maintain.
• Immediate feedback: every hand movement produces visible response.
• Stable: the mapping is deterministic and absolute (no drift).
• Comfortable: the user can rest between movements without losing state.

Known limitations
-----------------
• The object always follows the hand — no concept of "letting go".
• Roll is always 0 (no roll signal from position alone).
• Cannot express incremental rotation beyond the physical range of hand motion.

This strategy is labelled Mode 1 in the HUD (key '1').
"""

from __future__ import annotations

import logging

from interaction.interaction_strategy import InteractionStrategy
from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand

logger = logging.getLogger(__name__)


class PositionMappingStrategy(InteractionStrategy):
    """
    Direct position-to-rotation mapping strategy.

    Maps the hand centre (x, y) in normalised frame space to absolute
    yaw and pitch rotations of the object.

    No state is maintained between frames — this strategy is stateless.
    """

    name: str = "Position Mapping"

    # Rotation range mapped to the full frame
    _YAW_RANGE: float = 360.0    # degrees: -180 to +180
    _PITCH_RANGE: float = 180.0  # degrees: -90 to +90

    def reset(self) -> None:
        """No internal state to reset for this strategy."""
        logger.debug("PositionMappingStrategy reset (no-op — stateless).")

    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        """
        Map hand position to object rotation.

        Parameters
        ----------
        hand_pose : HandPose
            Current frame pose.

        Returns
        -------
        ManipulationCommand
            Absolute rotation derived from hand (x, y) position.
            Idle command if hand not detected.
        """
        if not hand_pose.is_detected:
            return ManipulationCommand.idle(
                mode_name=self.name,
                debug={"state": "no_hand"},
            )

        # Map [0, 1] → [-range/2, +range/2]
        yaw   = (hand_pose.x - 0.5) * self._YAW_RANGE
        pitch = (hand_pose.y - 0.5) * self._PITCH_RANGE

        return ManipulationCommand.with_absolute(
            yaw=yaw,
            pitch=pitch,
            roll=0.0,
            mode_name=self.name,
            debug={
                "state":  "tracking",
                "hand_x": f"{hand_pose.x:.3f}",
                "hand_y": f"{hand_pose.y:.3f}",
                "yaw":    f"{yaw:.1f}°",
                "pitch":  f"{pitch:.1f}°",
            },
        )
