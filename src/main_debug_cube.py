"""
stark-interaction-engine — Main Entry Point (Debug Cube Mode)
==============================================================
Interaction lab for testing and comparing 3D manipulation strategies
using a webcam and an OpenCV wireframe cube as the debug renderer.

Pipeline (per frame)
--------------------
  1. Capture frame from webcam
  2. HandTracker → LandmarkData           (vision layer)
  3. HandPose.from_landmark_data(...)     (abstraction boundary)
  4. InteractionEngine.update(hand_pose)  (interaction layer)
  5. Apply ManipulationCommand to cube    (render layer)
  6. HUD overlay + key handling

Keyboard controls
-----------------
  1 — PositionMappingStrategy  (direct hand position → rotation)
  2 — RelativeGrabStrategy     (pinch grab, relative motion, V1.1)
  3 — VirtualTrackballStrategy (project onto sphere, arc → rotation)
  4 — ArcballStrategy          (quaternion arcball — skeleton/TODO)
  Q — Quit

Strategy isolation
------------------
No MediaPipe types pass beyond this file.  Strategies receive only HandPose.
No pyautogui calls — this is a pure debug renderer, not a Fusion 360 driver.
"""

import logging
import time
from typing import Optional

import cv2
import numpy as np

from interaction.arcball_strategy import ArcballStrategy
from interaction.interaction_engine import InteractionEngine
from interaction.position_mapping_strategy import PositionMappingStrategy
from interaction.relative_grab_strategy import RelativeGrabStrategy
from interaction.virtual_trackball_strategy import VirtualTrackballStrategy
from models.hand_pose import HandPose
from models.manipulation_command import ManipulationCommand
from render.cube_viewer import CubeViewer
from utils.config import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_ID,
    CAMERA_WIDTH,
    PINCH_RELEASE_FRAMES_TOLERANCE,
    PINCH_RELEASE_THRESHOLD,
    PINCH_START_THRESHOLD,
)
from vision.hand_tracker import HandTracker, LandmarkData

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stark.debug_cube")


# ──────────────────────────────────────────────────────────────────────────────
# Cube state accumulator
# ──────────────────────────────────────────────────────────────────────────────

class CubeState:
    """
    Accumulates rotation from ManipulationCommand deltas and absolutes.

    The cube_viewer.draw() expects (pitch, yaw, roll) in degrees — this
    class bridges ManipulationCommand → CubeViewer.
    """

    def __init__(self) -> None:
        self.yaw:   float = 0.0
        self.pitch: float = 0.0
        self.roll:  float = 0.0

    def apply(self, cmd: ManipulationCommand) -> None:
        """Update cube rotation from a ManipulationCommand."""
        if cmd.rotation_absolute is not None:
            # Absolute mode: replace entirely (PositionMappingStrategy)
            self.yaw, self.pitch, self.roll = cmd.rotation_absolute
        elif cmd.active:
            # Delta mode: accumulate (RelativeGrab, VirtualTrackball)
            dy, dp, dr = cmd.rotation_delta
            self.yaw   += dy
            self.pitch += dp
            self.roll  += dr


# ──────────────────────────────────────────────────────────────────────────────
# Sticky pinch state (pre-filter for HandPose.pinch_active)
# ──────────────────────────────────────────────────────────────────────────────

class StickyPinch:
    """
    Hysteresis filter that computes HandPose.pinch_active from raw pinch_distance.

    This mirrors the logic formerly inside GestureDetector (cube mode) so that
    HandPose.pinch_active reflects a debounced boolean — useful for strategies
    that want a pre-filtered signal rather than implementing their own hysteresis.

    Note: RelativeGrabStrategy and VirtualTrackballStrategy manage their own
    internal sticky state from pinch_distance.  This is provided as a
    convenience field for future strategies that may prefer the boolean.
    """

    def __init__(self) -> None:
        self._active = False
        self._release_counter = 0

    def update(self, pinch_dist: float) -> bool:
        if not self._active:
            if pinch_dist < PINCH_START_THRESHOLD:
                self._active = True
                self._release_counter = 0
        else:
            if pinch_dist > PINCH_RELEASE_THRESHOLD:
                self._release_counter += 1
                if self._release_counter >= PINCH_RELEASE_FRAMES_TOLERANCE:
                    self._active = False
                    self._release_counter = 0
            else:
                self._release_counter = 0
        return self._active

    def reset(self) -> None:
        self._active = False
        self._release_counter = 0


# ──────────────────────────────────────────────────────────────────────────────
# HUD drawing
# ──────────────────────────────────────────────────────────────────────────────

# HUD colour palette
_C_CYAN   = (0, 255, 255)
_C_WHITE  = (255, 255, 255)
_C_GREY   = (180, 180, 180)
_C_GREEN  = (100, 255, 100)
_C_AMBER  = (0, 200, 255)
_C_RED    = (80, 80, 255)
_C_YELLOW = (0, 220, 255)
_C_DARK   = (0, 0, 0)

_FONT      = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SM   = 0.48
_FONT_MED  = 0.58
_FONT_BOLD = 2
_FONT_NORM = 1


def draw_hud(
    frame: np.ndarray,
    fps: float,
    hand_pose: HandPose,
    cmd: ManipulationCommand,
    cube: CubeState,
) -> None:
    """
    Draw the full debug HUD overlay on the frame.

    Layout (top-left box)
    ---------------------
    • FPS
    • Strategy name + active state
    • Pinch distance + pinch_active flag
    • Cube rotation (yaw / pitch / roll)
    • Strategy debug dict (key: value pairs)
    • Key bindings (bottom section)
    """
    H, W = frame.shape[:2]

    # ── Background panel ─────────────────────────────────────────────────
    panel_w, panel_h = 370, 290
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), _C_DARK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    y = 32

    # ── FPS ───────────────────────────────────────────────────────────────
    cv2.putText(frame, f"FPS: {fps:.1f}", (18, y), _FONT, _FONT_MED, _C_CYAN, _FONT_BOLD)
    y += 26

    # ── Strategy name + active state ─────────────────────────────────────
    state_str = "ACTIVE" if cmd.active else "idle"
    state_col = _C_RED if cmd.active else _C_GREY
    # Mark Position Mapping as the reference strategy
    strategy_label = cmd.mode_name
    if "Position" in cmd.mode_name:
        strategy_label = f"{cmd.mode_name}  [REF]"
    cv2.putText(frame, f"Mode: {strategy_label}", (18, y), _FONT, _FONT_SM, _C_YELLOW, _FONT_BOLD)
    y += 20
    cv2.putText(frame, f"State: {state_str}", (18, y), _FONT, _FONT_SM, state_col, _FONT_BOLD)
    y += 22

    # ── Hand detection ────────────────────────────────────────────────────
    hand_col = _C_GREEN if hand_pose.is_detected else _C_GREY
    hand_str = "detected" if hand_pose.is_detected else "not detected"
    cv2.putText(frame, f"Hand: {hand_str}", (18, y), _FONT, _FONT_SM, hand_col, _FONT_NORM)
    y += 18

    if hand_pose.is_detected:
        # Pinch distance
        pinch_col = _C_RED if hand_pose.pinch_active else _C_WHITE
        cv2.putText(
            frame,
            f"Pinch dist: {hand_pose.pinch_distance:.3f}  "
            f"{'[PINCH]' if hand_pose.pinch_active else ''}",
            (18, y), _FONT, _FONT_SM, pinch_col, _FONT_NORM,
        )
        y += 18
        # Position
        cv2.putText(
            frame,
            f"Pos: ({hand_pose.x:.3f}, {hand_pose.y:.3f})",
            (18, y), _FONT, _FONT_SM, _C_WHITE, _FONT_NORM,
        )
        y += 18
    else:
        y += 36  # Placeholder height

    # ── Cube rotation ─────────────────────────────────────────────────────
    cv2.putText(
        frame,
        f"Cube Yaw:{cube.yaw:7.1f}  Pitch:{cube.pitch:7.1f}  Roll:{cube.roll:6.1f}",
        (18, y), _FONT, _FONT_SM, _C_WHITE, _FONT_NORM,
    )
    y += 18

    # ── Strategy debug dict ───────────────────────────────────────────────
    if cmd.debug:
        for k, v in list(cmd.debug.items())[:4]:  # max 4 entries to fit panel
            cv2.putText(
                frame,
                f"  {k}: {v}",
                (18, y), _FONT, _FONT_SM, _C_GREY, _FONT_NORM,
            )
            y += 16

    # ── Key bindings (bottom of frame) ────────────────────────────────────
    key_y = H - 90
    cv2.rectangle(frame, (8, key_y - 14), (W - 8, H - 8), _C_DARK, -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    keys = [
        ("[1] Position Map [REF]", _C_GREEN),
        ("[2] Relative Grab", _C_YELLOW),
        ("[3] Trackball", _C_YELLOW),
        ("[4] Arcball (TODO)", _C_GREY),
        ("[Q] Quit", _C_AMBER),
    ]
    kx = 18
    for label, col in keys:
        cv2.putText(frame, label, (kx, H - 32), _FONT, 0.42, col, 1)
        cv2.putText(frame, label, (kx, H - 14), _FONT, 0.42, _C_GREY, 1)
        kx += (W - 36) // len(keys)

    # Cleaner: draw all key hints on a single row
    hint = "  |  ".join(lbl for lbl, _ in keys)
    cv2.putText(frame, hint, (18, H - 18), _FONT, 0.40, _C_GREY, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=== Stark Interaction Engine — Debug Cube v2.0 ===")

    # ── Camera ─────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
    if not cap.isOpened():
        logger.error("Failed to open camera (ID=%d).", CAMERA_ID)
        return

    # ── Vision ─────────────────────────────────────────────────────────────
    tracker = HandTracker()

    # ── Interaction layer ───────────────────────────────────────────────────
    strategies = [
        PositionMappingStrategy(),
        RelativeGrabStrategy(),
        VirtualTrackballStrategy(),
        ArcballStrategy(),
    ]
    engine = InteractionEngine(initial_strategy=strategies[1])  # Default: Relative Grab
    sticky_pinch = StickyPinch()

    # ── Render ─────────────────────────────────────────────────────────────
    cube_viewer = CubeViewer(size=200.0)
    cube_state  = CubeState()

    # ── FPS tracking ───────────────────────────────────────────────────────
    start_time = time.perf_counter()
    prev_time  = start_time
    fps_ema    = 0.0

    logger.info(
        "Active strategy: '%s' | Keys: 1-4 to switch, Q to quit",
        engine.strategy_name,
    )

    # ── Main loop ───────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Dropped frame.")
            break

        frame = cv2.flip(frame, 1)

        # Step 1 — Vision: get LandmarkData
        timestamp_ms = int((time.perf_counter() - start_time) * 1000)
        frame, landmark_data = tracker.process_and_draw(frame, timestamp_ms)

        # Step 2 — Build HandPose (abstraction boundary — no MediaPipe beyond here)
        if landmark_data is not None:
            pinch_dist   = landmark_data.euclidean_distance(4, 8)
            pinch_active = sticky_pinch.update(pinch_dist)
            hand_pose    = HandPose.from_landmark_data(
                landmark_data,
                timestamp_ms,
                pinch_active=pinch_active,
                include_raw=False,
            )
        else:
            sticky_pinch.reset()
            hand_pose = HandPose.not_detected(timestamp_ms)

        # Step 3 — Interaction engine
        cmd: ManipulationCommand = engine.update(hand_pose)

        # Step 4 — Apply command to cube state
        cube_state.apply(cmd)

        # Step 5 — Render cube
        cube_color = _C_RED if cmd.active else _C_GREEN
        cube_viewer.draw(
            frame,
            center=(CAMERA_WIDTH // 2, CAMERA_HEIGHT // 2),
            pitch_deg=cube_state.pitch,
            yaw_deg=cube_state.yaw,
            roll_deg=cube_state.roll,
            color=cube_color,
            thickness=2,
        )

        # Step 6 — FPS + HUD
        now      = time.perf_counter()
        raw_fps  = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps_ema  = 0.1 * raw_fps + 0.9 * fps_ema

        draw_hud(frame, fps_ema, hand_pose, cmd, cube_state)

        cv2.imshow("Stark Interaction Engine [DEBUG CUBE]", frame)

        # ── Key handling ──────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('1'):
            engine.set_strategy(strategies[0])
            cube_state = CubeState()
            logger.info("Switched → %s", engine.strategy_name)
        elif key == ord('2'):
            engine.set_strategy(strategies[1])
            cube_state = CubeState()
            logger.info("Switched → %s", engine.strategy_name)
        elif key == ord('3'):
            engine.set_strategy(strategies[2])
            cube_state = CubeState()
            logger.info("Switched → %s", engine.strategy_name)
        elif key == ord('4'):
            engine.set_strategy(strategies[3])
            cube_state = CubeState()
            logger.info("Switched → %s", engine.strategy_name)

    # ── Cleanup ─────────────────────────────────────────────────────────────
    logger.info("Shutting down...")
    cap.release()
    cv2.destroyAllWindows()
    tracker.close()
    logger.info("=== Stopped cleanly ===")


if __name__ == "__main__":
    main()
