"""
stark-interaction-engine — ManipulationCommand Model
=====================================================
Unified output type produced by every InteractionStrategy.

Design contract
---------------
Every strategy's ``update()`` method returns exactly one ManipulationCommand
per frame.  The renderer, controller, or adapter translates this command into
engine-specific operations (cube rotation, Blender viewport orbit, etc.).

This decoupling means:
  • The debug cube renderer reads ManipulationCommand — not gesture events.
  • A future Blender adapter reads ManipulationCommand — same interface.
  • Changing a strategy never requires touching the renderer.

Fields
------
active : bool
    True if the strategy is currently applying a transformation.
    False during idle / hand not detected.

rotation_delta : tuple[float, float, float]
    (yaw_delta, pitch_delta, roll_delta) incremental rotation in degrees.
    Applied additively to the current object rotation each frame.
    Used by RelativeGrabStrategy and VirtualTrackballStrategy.

rotation_absolute : tuple[float, float, float] | None
    (yaw, pitch, roll) absolute rotation in degrees.
    If not None, REPLACES the current object rotation entirely.
    Used by PositionMappingStrategy.
    None for strategies that emit only deltas.

zoom_delta : float
    Zoom increment for this frame.  Positive = zoom in, negative = out.
    0.0 when no zoom is active.  Reserved for future depth-based strategies.

translation_delta : tuple[float, float, float]
    (tx, ty, tz) translation increment for this frame.
    0.0 on all axes for rotation-only strategies.
    Reserved for future translation strategies.

mode_name : str
    Human-readable name of the strategy that produced this command.
    Used by the HUD and logging.

debug : dict
    Arbitrary key→value pairs for HUD display and strategy tuning.
    Each strategy populates this with its internal state.
    Keys should be short strings for compact HUD display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ManipulationCommand:
    """
    Unified manipulation output from an InteractionStrategy.

    Renderers and adapters consume this type exclusively.
    """

    # ── Activity ──────────────────────────────────────────────────────────
    active: bool = False
    """True when the strategy is actively transforming an object."""

    # ── Rotation ─────────────────────────────────────────────────────────
    rotation_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """(yaw_Δ, pitch_Δ, roll_Δ) additive rotation in degrees per frame."""

    rotation_absolute: Optional[tuple[float, float, float]] = None
    """
    (yaw, pitch, roll) absolute rotation in degrees.
    When set, replaces the current rotation entirely (PositionMappingStrategy).
    """

    # ── Zoom / Translation ────────────────────────────────────────────────
    zoom_delta: float = 0.0
    """Zoom increment this frame.  Positive = in, negative = out."""

    translation_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """(tx, ty, tz) translation increment in normalised units per frame."""

    # ── Metadata ─────────────────────────────────────────────────────────
    mode_name: str = "unknown"
    """Name of the strategy that produced this command."""

    debug: dict = field(default_factory=dict)
    """
    Strategy-specific debug data for HUD display and tuning.
    Example keys: 'grab_state', 'release_counter', 'pinch_dist'.
    """

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def idle(cls, mode_name: str = "unknown", debug: Optional[dict] = None) -> "ManipulationCommand":
        """Return an inactive no-op command (hand not detected or no gesture)."""
        return cls(active=False, mode_name=mode_name, debug=debug or {})

    @classmethod
    def with_delta(
        cls,
        yaw_delta: float,
        pitch_delta: float,
        roll_delta: float = 0.0,
        mode_name: str = "unknown",
        debug: Optional[dict] = None,
    ) -> "ManipulationCommand":
        """Convenience constructor for rotation-delta strategies."""
        return cls(
            active=True,
            rotation_delta=(yaw_delta, pitch_delta, roll_delta),
            rotation_absolute=None,
            mode_name=mode_name,
            debug=debug or {},
        )

    @classmethod
    def with_absolute(
        cls,
        yaw: float,
        pitch: float,
        roll: float = 0.0,
        mode_name: str = "unknown",
        debug: Optional[dict] = None,
    ) -> "ManipulationCommand":
        """Convenience constructor for absolute-rotation strategies."""
        return cls(
            active=True,
            rotation_delta=(0.0, 0.0, 0.0),
            rotation_absolute=(yaw, pitch, roll),
            mode_name=mode_name,
            debug=debug or {},
        )

    def __repr__(self) -> str:
        rot = (
            f"abs={self.rotation_absolute}"
            if self.rotation_absolute is not None
            else f"delta={tuple(round(v, 2) for v in self.rotation_delta)}"
        )
        return f"ManipulationCommand(active={self.active}, {rot}, mode='{self.mode_name}')"
