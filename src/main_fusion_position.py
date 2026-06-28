"""
stark-interaction-engine — Fusion 360 via Position Mapping
===========================================================
Drives Fusion 360 Free Orbit using the Position Mapping gold standard:
the normalised (x, y) offset of the hand from the screen centre is
mapped directly to pyautogui.moveRel() calls.

Pipeline (per frame)
--------------------
  1. Webcam → HandTracker → LandmarkData
  2. HandPose.from_landmark_data()
  3. Compute (offset_x, offset_y) = (hand.x - 0.5, hand.y - 0.5)
  4. Apply dead zone: offsets < FUSION_POS_DEAD_ZONE → 0
  5. Scale by FUSION_POS_SENSITIVITY × FUSION_POS_OS_GAIN → pixel delta
  6. When Fusion mode ON + hand detected → hold Shift + MMB + send moveRel
  7. When Fusion mode OFF / hand absent → release Shift + MMB

Keyboard controls
-----------------
  G — Toggle Fusion mode ON / OFF
  R — Emergency release (force-release all OS inputs immediately)
  Q — Quit (with emergency release on exit)

Algorithm — Position Mapping as velocity signal
-----------------------------------------------
Unlike the Debug Cube mode where (x, y) → absolute rotation, here
(x, y) → velocity (pixels per frame).  The farther the hand from
the screen centre, the faster the camera rotates.

Dead zone geometry:
  offset_x = hand.x - 0.5   (range: -0.5 to +0.5)
  offset_y = hand.y - 0.5

  if |offset_x| < DEAD_ZONE: offset_x = 0
  else: offset_x = sign(offset_x) × (|offset_x| - DEAD_ZONE)
  (slope continuation — no jump at threshold boundary)

Pixel delta:
  effective_range = 0.5 - DEAD_ZONE
  px = (offset_x / effective_range) × SENSITIVITY × OS_GAIN

Win32 timing compliance
-----------------------
Follows the same pattern as CameraController (v3.1):
  • keyDown('shift') → sleep(20ms) → mouseDown('middle')  on mode start
  • moveRel() only during active control
  • mouseUp('middle') → keyUp('shift')                    on mode end
  • pyautogui.PAUSE = 0.005 (5 ms inter-call gap)
  • OS_GAIN multiplier for Win32 threshold compensation
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional

import cv2
import numpy as np
import pyautogui

from models.hand_pose import HandPose
from utils.config import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_ID,
    CAMERA_WIDTH,
    FUSION_POS_DEAD_ZONE,
    FUSION_POS_DRAG_KICKSTART_PX,
    FUSION_POS_MODIFIER_SETTLE_MS,
    FUSION_POS_OS_GAIN,
    FUSION_POS_SENSITIVITY,
)
from vision.hand_tracker import HandTracker, LandmarkData

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stark.fusion_pos")

# ── pyautogui global settings (same as CameraController) ──────────────────────
pyautogui.FAILSAFE = True   # Mouse corner (0,0) raises FailSafeException → safe abort
pyautogui.PAUSE   = 0.005  # 5 ms inter-call gap for Fusion 360's Win32 message pump


# ──────────────────────────────────────────────────────────────────────────────
# Position → Pixel delta computation
# ──────────────────────────────────────────────────────────────────────────────

def _apply_dead_zone(offset: float, dead_zone: float) -> float:
    """
    Apply slope-continuation dead zone to a single axis offset.

    Inside dead zone:  returns 0.0 (no movement).
    Outside dead zone: returns (|offset| - dead_zone) × sign(offset).
                       Signal starts from 0 at the dead zone boundary —
                       no discontinuous jump.

    Parameters
    ----------
    offset : float
        Hand offset from centre in [-0.5, 0.5].
    dead_zone : float
        Dead zone half-radius in the same units.
    """
    abs_off = abs(offset)
    if abs_off < dead_zone:
        return 0.0
    sign = 1.0 if offset > 0.0 else -1.0
    return sign * (abs_off - dead_zone)


def _compute_pixel_delta(
    hand_pose: HandPose,
    dead_zone: float,
    sensitivity: float,
    os_gain: float,
) -> tuple[int, int, float, float]:
    """
    Convert hand position to a pixel delta for pyautogui.moveRel.

    Parameters
    ----------
    hand_pose   : HandPose   — current frame pose (must be detected)
    dead_zone   : float      — dead zone radius (normalised)
    sensitivity : float      — pixels per frame at max offset
    os_gain     : float      — Win32 threshold compensation multiplier

    Returns
    -------
    tuple[int, int, float, float]
        (pixel_dx, pixel_dy, raw_offset_x, raw_offset_y)
        raw offsets are the pre-dead-zone values for HUD display.
    """
    raw_x = hand_pose.x - 0.5   # [-0.5, +0.5]
    raw_y = hand_pose.y - 0.5

    # Slope-continuation dead zone
    eff_x = _apply_dead_zone(raw_x, dead_zone)
    eff_y = _apply_dead_zone(raw_y, dead_zone)

    # Normalise to effective range
    effective_range = max(0.5 - dead_zone, 1e-6)
    norm_x = eff_x / effective_range   # [-1, +1]
    norm_y = eff_y / effective_range

    # Scale to pixels
    px = norm_x * sensitivity * os_gain
    py = norm_y * sensitivity * os_gain

    return int(round(px)), int(round(py)), raw_x, raw_y


# ──────────────────────────────────────────────────────────────────────────────
# Fusion OS input controller
# ──────────────────────────────────────────────────────────────────────────────

class FusionPositionController:
    """
    Manages the OS-level Shift + Middle Mouse Button state for Fusion 360.

    Follows the same Win32-compliant pattern as CameraController v3.1:
      • Single _is_dragging bool as the sole OS-input state arbiter.
      • 20 ms settle between Shift down and MMB down.
      • Drag kickstart nudge to cross Fusion 360's minimum-drag threshold.
      • Emergency release is always safe to call (idempotent).
    """

    def __init__(self) -> None:
        self._is_dragging: bool = False
        logger.info(
            "FusionPositionController initialised "
            "(PAUSE=%.3fs | Settle=%.0fms | OS_GAIN=%.1f | "
            "Sensitivity=%.1f | DeadZone=%.2f).",
            pyautogui.PAUSE,
            FUSION_POS_MODIFIER_SETTLE_MS * 1000,
            FUSION_POS_OS_GAIN,
            FUSION_POS_SENSITIVITY,
            FUSION_POS_DEAD_ZONE,
        )

    @property
    def is_dragging(self) -> bool:
        return self._is_dragging

    def start(self) -> None:
        """
        Engage Fusion 360 Free Orbit — called once when control activates.

        Win32 sequence (identical to CameraController.on_fist_start):
          keyDown('shift') → sleep(20ms) → mouseDown('middle') → nudge(5px)
        """
        if self._is_dragging:
            return
        logger.info("Fusion START — engaging Shift + MMB.")
        pyautogui.keyDown("shift")
        time.sleep(FUSION_POS_MODIFIER_SETTLE_MS)
        pyautogui.mouseDown(button="middle")
        # Kickstart: cross Fusion 360's minimum-drag-distance filter
        pyautogui.moveRel(
            FUSION_POS_DRAG_KICKSTART_PX,
            FUSION_POS_DRAG_KICKSTART_PX,
            duration=0,
        )
        self._is_dragging = True

    def move(self, pixel_dx: int, pixel_dy: int) -> None:
        """Send one frame's pixel delta to Fusion 360 (moveRel only)."""
        if not self._is_dragging:
            return
        if pixel_dx == 0 and pixel_dy == 0:
            return
        pyautogui.moveRel(pixel_dx, pixel_dy, duration=0)

    def stop(self) -> None:
        """
        Release Fusion 360 Free Orbit — release order is MMB then Shift.
        Anti-freeze guard prevents double-firing.
        """
        if not self._is_dragging:
            return
        logger.info("Fusion STOP — releasing MMB + Shift.")
        pyautogui.mouseUp(button="middle")
        pyautogui.keyUp("shift")
        self._is_dragging = False

    def emergency_release(self) -> None:
        """
        Force-release all held inputs regardless of internal state.
        Safe to call at any time — pyautogui release calls are idempotent.
        """
        logger.warning("EMERGENCY RELEASE — force-releasing all OS inputs.")
        try:
            pyautogui.mouseUp(button="middle")
        except Exception:
            pass
        try:
            pyautogui.keyUp("shift")
        except Exception:
            pass
        self._is_dragging = False


# ──────────────────────────────────────────────────────────────────────────────
# HUD drawing
# ──────────────────────────────────────────────────────────────────────────────

_FONT   = cv2.FONT_HERSHEY_SIMPLEX
_C_CYAN  = (0, 255, 255)
_C_WHITE = (255, 255, 255)
_C_GREY  = (180, 180, 180)
_C_GREEN = (80, 220, 80)
_C_RED   = (80, 80, 255)
_C_AMBER = (0, 200, 255)
_C_DARK  = (0, 0, 0)


def draw_hud(
    frame: np.ndarray,
    fps: float,
    hand_pose: HandPose,
    fusion_mode: bool,
    is_dragging: bool,
    pixel_dx: int,
    pixel_dy: int,
    raw_offset_x: float,
    raw_offset_y: float,
) -> None:
    """
    Draw the Fusion 360 Position Mapping debug HUD.

    Displays:
      • FPS
      • Fusion mode ON / OFF
      • Control active (Shift + MMB held)
      • Hand detected
      • Raw offset (x, y) from centre — dead zone shown visually
      • Pixel delta (dx, dy) sent to Fusion 360
      • Key hints: G toggle, R emergency, Q quit
    """
    H, W = frame.shape[:2]

    # ── Background panel ─────────────────────────────────────────────────
    panel_w, panel_h = 380, 220
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), _C_DARK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    y = 32

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (18, y), _FONT, 0.58, _C_CYAN, 2)
    y += 26

    # Fusion mode
    fusion_str = "ON  (G to disable)" if fusion_mode else "OFF (G to enable)"
    fusion_col = _C_GREEN if fusion_mode else _C_RED
    cv2.putText(frame, f"Fusion Mode: {fusion_str}", (18, y), _FONT, 0.52, fusion_col, 2)
    y += 22

    # Control active (Shift + MMB)
    ctrl_str = "Shift+MMB HELD" if is_dragging else "not active"
    ctrl_col  = _C_RED if is_dragging else _C_GREY
    cv2.putText(frame, f"Control: {ctrl_str}", (18, y), _FONT, 0.50, ctrl_col, 1)
    y += 20

    # Hand
    hand_str = "detected" if hand_pose.is_detected else "NOT DETECTED"
    hand_col = _C_GREEN if hand_pose.is_detected else _C_GREY
    cv2.putText(frame, f"Hand: {hand_str}", (18, y), _FONT, 0.50, hand_col, 1)
    y += 20

    if hand_pose.is_detected:
        # Offset from centre
        cv2.putText(
            frame,
            f"Offset: ({raw_offset_x:+.3f}, {raw_offset_y:+.3f})  DZ={FUSION_POS_DEAD_ZONE:.2f}",
            (18, y), _FONT, 0.47, _C_WHITE, 1,
        )
        y += 18
        # Pixel delta
        delta_col = _C_AMBER if (pixel_dx != 0 or pixel_dy != 0) else _C_GREY
        cv2.putText(
            frame,
            f"Pixel delta: dx={pixel_dx:+4d}  dy={pixel_dy:+4d}",
            (18, y), _FONT, 0.47, delta_col, 1,
        )
        y += 18

    # ── Dead zone indicator (small crosshair overlay in corner) ──────────
    _draw_dead_zone_indicator(frame, hand_pose, raw_offset_x, raw_offset_y)

    # ── Key hints ─────────────────────────────────────────────────────────
    cv2.putText(
        frame,
        "[G] Toggle Fusion   [R] Emergency Release   [Q] Quit",
        (18, H - 18), _FONT, 0.43, _C_GREY, 1,
    )


def _draw_dead_zone_indicator(
    frame: np.ndarray,
    hand_pose: HandPose,
    raw_x: float,
    raw_y: float,
) -> None:
    """
    Draw a small position indicator in the bottom-right corner showing:
      • The dead zone circle
      • Current hand offset position
    """
    H, W = frame.shape[:2]
    cx, cy = W - 80, H - 80
    r_outer = 60
    r_dz    = int(r_outer * FUSION_POS_DEAD_ZONE / 0.5)

    # Dead zone circle (grey)
    cv2.circle(frame, (cx, cy), r_dz, (100, 100, 100), 1, cv2.LINE_AA)
    # Outer boundary (dark grey)
    cv2.circle(frame, (cx, cy), r_outer, (60, 60, 60), 1, cv2.LINE_AA)
    # Crosshair
    cv2.line(frame, (cx - r_outer, cy), (cx + r_outer, cy), (60, 60, 60), 1)
    cv2.line(frame, (cx, cy - r_outer), (cx, cy + r_outer), (60, 60, 60), 1)

    if hand_pose.is_detected:
        # Hand position dot
        dot_x = int(cx + raw_x * r_outer * 2)
        dot_y = int(cy + raw_y * r_outer * 2)
        in_dz = math.hypot(raw_x, raw_y) < FUSION_POS_DEAD_ZONE
        dot_col = (100, 100, 100) if in_dz else _C_AMBER
        cv2.circle(frame, (dot_x, dot_y), 5, dot_col, -1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=== Stark Interaction Engine — Fusion 360 Position Mapping ===")
    logger.info(
        "Config: sensitivity=%.1f | dead_zone=%.2f | os_gain=%.1f",
        FUSION_POS_SENSITIVITY, FUSION_POS_DEAD_ZONE, FUSION_POS_OS_GAIN,
    )

    # ── Camera ─────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
    if not cap.isOpened():
        logger.error("Failed to open camera (ID=%d).", CAMERA_ID)
        return

    # ── Components ─────────────────────────────────────────────────────────
    tracker    = HandTracker()
    controller = FusionPositionController()

    # ── State ──────────────────────────────────────────────────────────────
    fusion_mode: bool = False   # Toggled with G
    start_time = time.perf_counter()
    prev_time  = start_time
    fps_ema    = 0.0

    logger.info("G = toggle Fusion mode | R = emergency release | Q = quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Dropped frame.")
                break

            frame = cv2.flip(frame, 1)

            # ── Vision ───────────────────────────────────────────────────────
            timestamp_ms = int((time.perf_counter() - start_time) * 1000)
            frame, landmark_data = tracker.process_and_draw(frame, timestamp_ms)

            # ── Build HandPose ────────────────────────────────────────────────
            if landmark_data is not None:
                hand_pose = HandPose.from_landmark_data(
                    landmark_data,
                    timestamp_ms,
                    include_raw=False,
                )
            else:
                hand_pose = HandPose.not_detected(timestamp_ms)

            # ── Position Mapping → Pixel delta ────────────────────────────────
            pixel_dx, pixel_dy, raw_x, raw_y = 0, 0, 0.0, 0.0

            if hand_pose.is_detected:
                pixel_dx, pixel_dy, raw_x, raw_y = _compute_pixel_delta(
                    hand_pose,
                    dead_zone=FUSION_POS_DEAD_ZONE,
                    sensitivity=FUSION_POS_SENSITIVITY,
                    os_gain=FUSION_POS_OS_GAIN,
                )

            # ── Fusion 360 control ────────────────────────────────────────────
            if fusion_mode and hand_pose.is_detected:
                if not controller.is_dragging:
                    controller.start()
                controller.move(pixel_dx, pixel_dy)
            else:
                # No hand or Fusion mode OFF → release if held
                if controller.is_dragging:
                    controller.stop()

            # ── FPS ───────────────────────────────────────────────────────────
            now = time.perf_counter()
            raw_fps  = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            fps_ema  = 0.1 * raw_fps + 0.9 * fps_ema

            # ── HUD ───────────────────────────────────────────────────────────
            draw_hud(
                frame, fps_ema, hand_pose,
                fusion_mode, controller.is_dragging,
                pixel_dx, pixel_dy, raw_x, raw_y,
            )

            cv2.imshow("Stark — Fusion 360 Position Mapping", frame)

            # ── Key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                break

            elif key == ord('g') or key == ord('G'):
                fusion_mode = not fusion_mode
                if not fusion_mode:
                    controller.stop()
                logger.info("Fusion mode: %s", "ON" if fusion_mode else "OFF")

            elif key == ord('r') or key == ord('R'):
                controller.emergency_release()
                fusion_mode = False
                logger.warning("Emergency release triggered by user (R key).")

    except pyautogui.FailSafeException:
        logger.warning("pyautogui FAILSAFE triggered (mouse moved to corner).")
        controller.emergency_release()

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received.")

    finally:
        # ── Guaranteed cleanup ─────────────────────────────────────────────
        logger.info("Shutting down — releasing all OS inputs...")
        controller.emergency_release()
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        logger.info("=== Stopped cleanly ===")


if __name__ == "__main__":
    main()
