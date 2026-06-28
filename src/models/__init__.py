"""
stark-interaction-engine — Models Package
==========================================
Expose the two core data contracts of the engine:

  • HandPose            — abstracted hand state (MediaPipe-agnostic)
  • ManipulationCommand — unified output of every InteractionStrategy
"""

from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand

__all__ = ["HandPose", "ManipulationCommand"]
