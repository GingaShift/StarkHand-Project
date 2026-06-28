"""
stark-interaction-engine — InteractionStrategy Abstract Base Class
==================================================================
Defines the protocol that every interaction strategy must implement.

Design
------
Each strategy is a self-contained, stateful object that:
  1. Receives a ``HandPose`` (MediaPipe-agnostic hand snapshot).
  2. Maintains internal state (anchors, accumulators, smoothers).
  3. Produces a ``ManipulationCommand`` describing the desired 3D transformation.

Strategies never read LandmarkData — only HandPose.  This ensures that
switching the vision backend does not require modifying any strategy.

Creating a new strategy
-----------------------
Subclass ``InteractionStrategy`` and implement:

    class MyStrategy(InteractionStrategy):
        name = "My Strategy"

        def reset(self) -> None:
            # Clear all internal state (called on strategy switch and on request)
            ...

        def update(self, hand_pose: HandPose) -> ManipulationCommand:
            # Process one frame and return a command
            ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand


class InteractionStrategy(ABC):
    """
    Abstract base class for all 3D interaction strategies.

    Subclasses must define the class attribute ``name`` and implement
    ``reset()`` and ``update()``.

    Lifecycle
    ---------
    1. Instantiate the strategy once.
    2. Call ``update(hand_pose)`` every frame.
    3. Call ``reset()`` when switching strategies or on gesture interruption.
    """

    #: Human-readable strategy name — shown in the HUD.
    name: str = "Unnamed Strategy"

    @abstractmethod
    def reset(self) -> None:
        """
        Reset all internal state to initial conditions.

        Called by InteractionEngine when:
          • The active strategy is changed (``engine.set_strategy(...)``).
          • An explicit reset is requested (``engine.reset()``).

        Implementations must clear anchors, accumulators, and smoothers.
        """
        ...

    @abstractmethod
    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        """
        Process one frame of hand pose data and produce a manipulation command.

        Parameters
        ----------
        hand_pose : HandPose
            Current frame's hand pose.  Always check ``hand_pose.is_detected``
            before accessing positional fields.

        Returns
        -------
        ManipulationCommand
            The desired 3D transformation for this frame.
            Return ``ManipulationCommand.idle(mode_name=self.name)`` when inactive.
        """
        ...
