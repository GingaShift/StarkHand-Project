"""
stark-interaction-engine — Fusion 360 via Position Mapping (Grab/Fist Mode)
===========================================================================
Drives Fusion 360 Free Orbit using the Position Mapping strategy, triggered
by a robust Fist/Grab gesture detector.

This is a separate test file to keep 'main_fusion_position.py' untouched.

Key features:
-------------
  1. Position Mapping (hand position relative to center maps to pixel delta).
  2. Asymmetric hysteresis state machine for GRAB/OPEN/LOST detection:
     - Enter GRAB after 2 consecutive frames of closed fist.
     - Exit GRAB after 4 consecutive frames of open hand.
  3. Immediate release of OS inputs when transitioning to OPEN or LOST.
  4. Real-time Roll detection (L5 to L17 angle) and Delta Roll display since GRAB start.
  5. Enhanced HUD showing grab states and roll feedback.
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
logger = logging.getLogger("stark.fusion_pos_grab")

# ── pyautogui global settings ────────────────────────────────────────────────
pyautogui.FAILSAFE = True
pyautogui.PAUSE   = 0.005  # 5 ms inter-call gap for Fusion 360's Win32 message pump


# ──────────────────────────────────────────────────────────────────────────────
# Grab Gesture Classification & Filtering
# ──────────────────────────────────────────────────────────────────────────────

def _detect_fist_frame(landmark_data: LandmarkData) -> bool:
    """
    Detects if the hand landmarks form a closed fist in the current frame.
    Uses robust TIP-MCP distance thresholds for fingers and index-thumb check.
    """
    if len(landmark_data.landmarks) < 21:
        return False
    
    # 1. Check if index, middle, ring, pinky are curled into the palm
    # dist(TIP, MCP) < 0.13
    for tip, mcp in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        if landmark_data.euclidean_distance(tip, mcp) >= 0.13:
            return False
            
    # 2. Check if thumb is folded over index knuckle
    # dist(L4, L5) < 0.14
    if landmark_data.euclidean_distance(4, 5) >= 0.14:
        return False
        
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Position → Pixel delta computation
# ──────────────────────────────────────────────────────────────────────────────

def _apply_dead_zone(offset: float, dead_zone: float) -> float:
    """Apply slope-continuation dead zone to a single axis offset."""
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
    """Convert hand position to a pixel delta for pyautogui.moveRel."""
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
    """Manages the OS-level Shift + Middle Mouse Button state for Fusion 360."""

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
        """Engage Fusion 360 Free Orbit."""
        if self._is_dragging:
            return
        logger.info("Fusion START — engaging Shift + MMB.")
        pyautogui.keyDown("shift")
        time.sleep(FUSION_POS_MODIFIER_SETTLE_MS)
        pyautogui.mouseDown(button="middle")
        pyautogui.moveRel(
            FUSION_POS_DRAG_KICKSTART_PX,
            FUSION_POS_DRAG_KICKSTART_PX,
            duration=0,
        )
        self._is_dragging = True

    def move(self, pixel_dx: int, pixel_dy: int) -> None:
        """Send one frame's pixel delta to Fusion 360."""
        if not self._is_dragging:
            return
        if pixel_dx == 0 and pixel_dy == 0:
            return
        pyautogui.moveRel(pixel_dx, pixel_dy, duration=0)

    def stop(self) -> None:
        """Release Fusion 360 Free Orbit."""
        if not self._is_dragging:
            return
        logger.info("Fusion STOP — releasing MMB + Shift.")
        pyautogui.mouseUp(button="middle")
        pyautogui.keyUp("shift")
        self._is_dragging = False

    def emergency_release(self) -> None:
        """Force-release all held inputs."""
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
    grab_state: str,
    roll_angle: float,
    delta_roll: float,
) -> None:
    """Draw the Fusion 360 Grab/Fist Position Mapping HUD."""
    H, W = frame.shape[:2]

    # ── Background panel ─────────────────────────────────────────────────
    panel_w, panel_h = 390, 240
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), _C_DARK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    y = 32

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (18, y), _FONT, 0.58, _C_CYAN, 2)
    y += 26

    # State: OPEN / GRAB / LOST (Huge indicator)
    if grab_state == "GRAB":
        state_col = _C_AMBER
    elif grab_state == "OPEN":
        state_col = _C_GREEN
    else:
        state_col = _C_RED
    cv2.putText(frame, f"STATE: {grab_state}", (18, y), _FONT, 0.65, state_col, 2)
    y += 26

    # Fusion mode
    fusion_str = "ON  (G to disable)" if fusion_mode else "OFF (G to enable)"
    fusion_col = _C_GREEN if fusion_mode else _C_RED
    cv2.putText(frame, f"Fusion Mode: {fusion_str}", (18, y), _FONT, 0.52, fusion_col, 2)
    y += 22

    # Control active (Shift + MMB)
    ctrl_str = "Shift+MMB HELD" if is_dragging else "not active"
    ctrl_col  = _C_AMBER if is_dragging else _C_GREY
    cv2.putText(frame, f"OS Dragging: {ctrl_str}", (18, y), _FONT, 0.50, ctrl_col, 1)
    y += 20

    # Hand detection status
    hand_str = "detected" if hand_pose.is_detected else "NOT DETECTED"
    hand_col = _C_GREEN if hand_pose.is_detected else _C_GREY
    cv2.putText(frame, f"Hand: {hand_str}", (18, y), _FONT, 0.50, hand_col, 1)
    y += 20

    if hand_pose.is_detected:
        # Offset and Dead zone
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
        # Roll angle and Delta roll
        cv2.putText(
            frame,
            f"Roll: {roll_angle:+.1f} deg | Delta Roll: {delta_roll:+.1f} deg",
            (18, y), _FONT, 0.47, _C_CYAN, 1,
        )
        y += 18

    # ── Dead zone indicator ──────────────────────────────────────────────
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
    """Draw dead zone crosshair indicator in the bottom-right corner."""
    H, W = frame.shape[:2]
    cx, cy = W - 80, H - 80
    r_outer = 60
    r_dz    = int(r_outer * FUSION_POS_DEAD_ZONE / 0.5)

    cv2.circle(frame, (cx, cy), r_dz, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r_outer, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.line(frame, (cx - r_outer, cy), (cx + r_outer, cy), (60, 60, 60), 1)
    cv2.line(frame, (cx, cy - r_outer), (cx, cy + r_outer), (60, 60, 60), 1)

    if hand_pose.is_detected:
        dot_x = int(cx + raw_x * r_outer * 2)
        dot_y = int(cy + raw_y * r_outer * 2)
        in_dz = math.hypot(raw_x, raw_y) < FUSION_POS_DEAD_ZONE
        dot_col = (100, 100, 100) if in_dz else _C_AMBER
        cv2.circle(frame, (dot_x, dot_y), 5, dot_col, -1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=== Stark Hand V1 Grab-Optimized Position Mapping ===")
    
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
    fusion_mode: bool = False
    start_time = time.perf_counter()
    prev_time  = start_time
    fps_ema    = 0.0

    # Grab detection state machines variables
    grab_state = "LOST"         # "LOST", "OPEN", "GRAB"
    confirm_counter = 0
    release_counter = 0
    anchor_roll = 0.0
    roll_angle = 0.0
    delta_roll = 0.0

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

            # ── Hand Pose & Grab FSM ──────────────────────────────────────────
            if landmark_data is not None:
                hand_pose = HandPose.from_landmark_data(
                    landmark_data,
                    timestamp_ms,
                    include_raw=False,
                )
                
                # Roll angle calculation: Index MCP (5) to Pinky MCP (17)
                l5 = landmark_data.get(5)
                l17 = landmark_data.get(17)
                roll_angle = math.degrees(math.atan2(l17.y - l5.y, l17.x - l5.x))
                
                # Evaluate fist state for this frame
                is_fist_frame = _detect_fist_frame(landmark_data)
                
                if is_fist_frame:
                    confirm_counter += 1
                    release_counter = 0
                    if confirm_counter >= 2:
                        if grab_state != "GRAB":
                            logger.info("Gesture transitioned to GRAB (Fist confirmed).")
                            grab_state = "GRAB"
                            anchor_roll = roll_angle  # Freeze anchor roll
                else:
                    release_counter += 1
                    confirm_counter = 0
                    if release_counter >= 4:  # Exit after 4 negative frames max
                        if grab_state != "OPEN":
                            logger.info("Gesture transitioned to OPEN.")
                            grab_state = "OPEN"

                # Calculate delta roll if GRAB is active
                if grab_state == "GRAB":
                    delta_roll = roll_angle - anchor_roll
                else:
                    delta_roll = 0.0

            else:
                hand_pose = HandPose.not_detected(timestamp_ms)
                grab_state = "LOST"
                confirm_counter = 0
                release_counter = 0
                delta_roll = 0.0
                roll_angle = 0.0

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
            # Maintain Shift + MMB only when: Fusion Mode is ON AND state is GRAB AND hand is detected
            if fusion_mode and grab_state == "GRAB" and hand_pose.is_detected:
                if not controller.is_dragging:
                    controller.start()
                controller.move(pixel_dx, pixel_dy)
            else:
                # Release immediately if state is OPEN or LOST, or Fusion is OFF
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
                grab_state, roll_angle, delta_roll
            )

            cv2.imshow("Stark — Fusion 360 Grab/Fist Position Mapping", frame)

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
                grab_state = "LOST"
                confirm_counter = 0
                release_counter = 0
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
