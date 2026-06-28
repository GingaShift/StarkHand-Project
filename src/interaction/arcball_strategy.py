"""
stark-interaction-engine — ArcballStrategy (Skeleton)
======================================================
Planned implementation: true arcball rotation using quaternions.

Status: SKELETON — not yet implemented.
The strategy is safe to instantiate and select — it returns idle commands.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ALGORITHM PLAN (for implementation)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The "arcball" is the seminal 3D rotation controller by Ken Shoemake (1992).
It treats the 2D screen as the projection of a unit sphere, and computes
a precise quaternion rotation for any arc traced on that sphere.

Unlike VirtualTrackballStrategy (which decomposes the axis into separate
yaw/pitch deltas), a true arcball accumulates a rotation quaternion —
ensuring there is NO gimbal lock and rotation composition is exact.

Steps (per frame during grab):
-------------------------------
1. Project 2D hand position onto unit sphere:
     Same projection as VirtualTrackballStrategy:
       px = (x - 0.5) / radius
       py = (y - 0.5) / radius
       pz = sqrt(1 - px²-py²) if inside sphere, else 0 (normalise to equator)

2. Compute rotation quaternion from p_prev to p_current:
     axis  = normalise(p_prev × p_current)
     angle = arccos(p_prev · p_current)
     q     = Quaternion(cos(angle/2), axis * sin(angle/2))

3. Accumulate into total rotation quaternion:
     q_total = q * q_total    (quaternion multiplication)

4. Convert q_total to Euler angles (yaw, pitch, roll) for the renderer:
     Uses standard quaternion-to-Euler conversion.
     Or pass the quaternion directly to adapters that support it.

5. Emit:
     ManipulationCommand with rotation_absolute = euler_from_quaternion(q_total)

Key differences from VirtualTrackballStrategy
----------------------------------------------
• Rotation is accumulated in quaternion space — no gimbal lock.
• The command emits ``rotation_absolute``, not ``rotation_delta``.
• The object orientation is exact at all times, not an accumulated approximation.
• This allows a "reset to identity" (q_total = identity quaternion).

Dependencies to implement
--------------------------
• A Quaternion class or numpy quaternion library.
  Options:
    - Pure Python implementation (portable, no extra deps)
    - scipy.spatial.transform.Rotation (available if scipy is installed)
    - pyquaternion (installable via pip)

This strategy is labelled Mode 4 in the HUD (key '4').
"""

from __future__ import annotations

import logging

from interaction.interaction_strategy import InteractionStrategy
from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand

logger = logging.getLogger(__name__)

_TODO_MESSAGE = (
    "ArcballStrategy: Not yet implemented. "
    "See module docstring for the planned algorithm."
)


class ArcballStrategy(InteractionStrategy):
    """
    Arcball rotation strategy — quaternion-based (SKELETON).

    Currently returns idle commands with a TODO indicator in the debug dict.
    Safe to select; it will not modify the object's rotation.

    To implement: see the module docstring for the full algorithm plan.
    """

    name: str = "Arcball (TODO)"

    def __init__(self) -> None:
        # TODO: initialise quaternion accumulator here
        # self._q_total = Quaternion.identity()
        logger.warning(_TODO_MESSAGE)

    def reset(self) -> None:
        """
        Reset rotation quaternion to identity.

        TODO: reset self._q_total = Quaternion.identity()
        """
        logger.debug("ArcballStrategy reset (no-op — not yet implemented).")

    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        """
        TODO: Implement quaternion arcball rotation.

        Current behaviour: always returns idle (object not moved).

        Implementation outline
        ----------------------
        1. Check hand_pose.is_detected.
        2. Check / manage pinch grab state.
        3. Project hand position onto unit sphere.
        4. Compute delta quaternion q = from_arc(p_prev, p_current).
        5. Accumulate: self._q_total = q * self._q_total
        6. Convert to Euler: yaw, pitch, roll = euler_from_quat(self._q_total)
        7. Return ManipulationCommand.with_absolute(yaw, pitch, roll, ...)
        """
        return ManipulationCommand.idle(
            mode_name=self.name,
            debug={
                "state":  "not_implemented",
                "todo":   "quaternion arcball",
                "hand":   str(hand_pose.is_detected),
            },
        )
