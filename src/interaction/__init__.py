"""
stark-interaction-engine — Interaction Package
===============================================
Exposes all interaction components for external use.

Available strategies
--------------------
  • PositionMappingStrategy   — direct position-to-rotation mapping
  • RelativeGrabStrategy      — relative pinch grab (V1.1 behaviour)
  • VirtualTrackballStrategy  — project-onto-sphere trackball
  • ArcballStrategy           — arcball skeleton (TODO)

Engine
------
  • InteractionEngine         — strategy container and dispatcher

Protocol
--------
  • InteractionStrategy       — abstract base class for all strategies
"""

from interaction.interaction_strategy import InteractionStrategy
from interaction.interaction_engine import InteractionEngine
from interaction.position_mapping_strategy import PositionMappingStrategy
from interaction.relative_grab_strategy import RelativeGrabStrategy
from interaction.virtual_trackball_strategy import VirtualTrackballStrategy
from interaction.arcball_strategy import ArcballStrategy

__all__ = [
    "InteractionStrategy",
    "InteractionEngine",
    "PositionMappingStrategy",
    "RelativeGrabStrategy",
    "VirtualTrackballStrategy",
    "ArcballStrategy",
]
