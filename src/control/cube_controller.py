"""
starkhand-lab — Cube Controller Module (Debug Mode)
===================================================
Maps the Open Hand gesture center position to 3D cube rotation angles.
"""

import logging

from gestures.smoothing import DeltaSmoother, EMAFilter
from utils.config import CUBE_ROTATION_SMOOTHING_ALPHA, CUBE_SENSITIVITY, CUBE_ROLL_DEAD_ZONE, CUBE_ROLL_SMOOTHING_ALPHA

logger = logging.getLogger(__name__)


class CubeController:
    """
    Stateful controller mapping pinch grab relative movement to pitch and yaw angles.
    """

    def __init__(self) -> None:
        self._smoother = DeltaSmoother(alpha=CUBE_ROTATION_SMOOTHING_ALPHA)
        self._roll_smoother = EMAFilter(alpha=CUBE_ROLL_SMOOTHING_ALPHA)
        
        # Current active rotation
        self._pitch: float = 0.0
        self._yaw: float = 0.0
        self._roll: float = 0.0
        
        # Base rotation (saved when grab is released)
        self._base_pitch: float = 0.0
        self._base_yaw: float = 0.0
        self._base_roll: float = 0.0
        
        # Grab anchor point
        self._anchor_x: float = 0.0
        self._anchor_y: float = 0.0
        self._anchor_roll: float = 0.0
        
        self._is_active: bool = False

        # Raw values for debug HUD
        self._raw_pitch: float = 0.0
        self._raw_yaw: float = 0.0
        self._raw_roll: float = 0.0

        logger.info("CubeController initialised (Debug Mode V1.2 - 3-Axis Grab).")

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def rotation(self) -> tuple[float, float, float]:
        """Returns (pitch, yaw, roll) in degrees."""
        return self._pitch, self._yaw, self._roll

    @property
    def debug_info(self) -> tuple[float, float, float, float, float, float]:
        """Returns (raw_yaw, raw_pitch, raw_roll, smooth_yaw, smooth_pitch, smooth_roll)."""
        return self._raw_yaw, self._raw_pitch, self._raw_roll, self._yaw, self._pitch, self._roll

    def on_grab_start(self, center_x: float, center_y: float, roll: float) -> None:
        self._is_active = True
        self._anchor_x = center_x
        self._anchor_y = center_y
        self._anchor_roll = roll
        self._smoother.reset()
        self._roll_smoother.reset()
        logger.info("CubeController: Grab started.")

    def on_grab_move(self, center_x: float, center_y: float, roll: float) -> None:
        if not self._is_active:
            return

        # Calculate relative movement from anchor
        delta_x = center_x - self._anchor_x
        delta_y = center_y - self._anchor_y
        
        # Roll delta with optional -1 multiplier if camera is flipped
        # (Assuming mirroring makes rotation visually counter-intuitive, but let's stick to geometric difference first)
        delta_roll = roll - self._anchor_roll
        
        # Simple dead zone for roll to prevent jitter
        if abs(delta_roll) < CUBE_ROLL_DEAD_ZONE:
            delta_roll = 0.0

        # Map movement to degrees
        # x -> yaw (left/right rotation)
        # y -> pitch (up/down rotation)
        # roll -> roll (Z rotation)
        self._raw_yaw = self._base_yaw + (delta_x * CUBE_SENSITIVITY)
        self._raw_pitch = self._base_pitch + (delta_y * CUBE_SENSITIVITY)
        self._raw_roll = self._base_roll + delta_roll

        # Apply smoothing
        self._yaw, self._pitch = self._smoother.smooth(self._raw_yaw, self._raw_pitch)
        self._roll = self._roll_smoother.update(self._raw_roll)

    def on_grab_end(self) -> None:
        self._is_active = False
        
        # Save current rotation as the new base
        self._base_yaw = self._yaw
        self._base_pitch = self._pitch
        self._base_roll = self._roll
        
        self._smoother.reset()
        self._roll_smoother.reset()
        logger.info("CubeController: Grab ended, rotation locked.")
