"""
stark-interaction-engine — InteractionEngine
=============================================
Central dispatcher that routes HandPose data to the active strategy
and returns a ManipulationCommand each frame.

Responsibilities
----------------
1. Hold a reference to the currently active InteractionStrategy.
2. Call strategy.update(hand_pose) each frame.
3. Cleanly switch between strategies (reset old + reset new).
4. Expose the current strategy name for HUD display.

Usage
-----
::

    from interaction import InteractionEngine, RelativeGrabStrategy

    engine = InteractionEngine(initial_strategy=RelativeGrabStrategy())

    # Per-frame loop
    command = engine.update(hand_pose)

    # Switch strategy (e.g., on key press)
    engine.set_strategy(VirtualTrackballStrategy())

Design notes
------------
• The engine itself is stateless beyond holding the strategy reference.
• State lives entirely within each strategy.
• set_strategy() always calls reset() on both the old and new strategy to
  ensure clean handover — no stale state leaks across strategy switches.
"""

from __future__ import annotations

import logging
from typing import Optional

from interaction.interaction_strategy import InteractionStrategy
from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand

logger = logging.getLogger(__name__)


class InteractionEngine:
    """
    Strategy container and per-frame dispatcher.

    Parameters
    ----------
    initial_strategy : InteractionStrategy
        The strategy active at startup.  Mandatory.
    """

    def __init__(self, initial_strategy: InteractionStrategy) -> None:
        self._strategy: InteractionStrategy = initial_strategy
        self._strategy.reset()
        logger.info(
            "InteractionEngine initialised with strategy: '%s'",
            self._strategy.name,
        )

    # ------------------------------------------------------------------
    # Strategy management
    # ------------------------------------------------------------------

    @property
    def current_strategy(self) -> InteractionStrategy:
        """The currently active strategy (read-only)."""
        return self._strategy

    @property
    def strategy_name(self) -> str:
        """Name of the active strategy — convenience accessor for HUD."""
        return self._strategy.name

    def set_strategy(self, new_strategy: InteractionStrategy) -> None:
        """
        Switch to a new interaction strategy.

        Resets the old strategy before switching so it can clean up state
        (e.g., release anchors, clear smoothers).  Then resets the new
        strategy to guarantee a clean start.

        Parameters
        ----------
        new_strategy : InteractionStrategy
            The strategy to activate.  Must not be None.

        Raises
        ------
        TypeError
            If new_strategy is not an InteractionStrategy instance.
        """
        if not isinstance(new_strategy, InteractionStrategy):
            raise TypeError(
                f"Expected InteractionStrategy, got {type(new_strategy).__name__}"
            )

        old_name = self._strategy.name
        self._strategy.reset()     # Clean up old strategy
        self._strategy = new_strategy
        self._strategy.reset()     # Clean up new strategy (guaranteed fresh start)

        logger.info(
            "InteractionEngine: switched '%s' → '%s'",
            old_name, self._strategy.name,
        )

    def reset(self) -> None:
        """
        Reset the active strategy without switching.

        Useful when the session pauses or the hand is lost for an extended
        period and you want to clear accumulated state.
        """
        self._strategy.reset()
        logger.debug(
            "InteractionEngine: reset forwarded to '%s'",
            self._strategy.name,
        )

    # ------------------------------------------------------------------
    # Per-frame dispatch
    # ------------------------------------------------------------------

    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        """
        Route hand pose to the active strategy and return the command.

        This is the primary call site — called every frame in the main loop.

        Parameters
        ----------
        hand_pose : HandPose
            Current frame's hand snapshot (may have is_detected=False).

        Returns
        -------
        ManipulationCommand
            Transformation command from the active strategy.
        """
        return self._strategy.update(hand_pose)
