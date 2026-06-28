"""
stark-interaction-engine — Fusion 360 V2  (main_fusion_v2.py)
==============================================================
Optimised entry point for Fusion 360 Free Orbit control.

Improvements over main_fusion_position.py (V1)
-----------------------------------------------
1. GESTURE ROBUSTNESS — FistDetector V2
   • Confidence-based fist scoring (geometric mean of curl ratios)
   • Asymmetric hysteresis: enter at conf ≥ 0.65 × 3 frames,
     exit at conf < 0.40 × 5 frames
   • States: OPEN / FIST / LOST — crystal-clear feedback
   • Roll completely disabled (not computed)

2. POSITION SMOOTHING — PositionFilter
   • Adaptive EMA: α=0.12 at rest → α=0.35 at speed
   • Stable when still, responsive when moving
   • Clean reset on hand loss / gesture end

3. PERFORMANCE MODE (toggle: P key)
   • Camera: 640×480 (vs 1280×720) → ~40% MediaPipe speedup
   • FPS cap: 20 fps (adaptive sleep)
   • HUD redrawn only 1 frame out of FUSION_PERF_HUD_SKIP
   • logging level raised to WARNING (no INFO spam in loop)
   • No pyautogui PAUSE (0.0 in perf mode vs 0.005 normally)

4. DISPLAY TOGGLE (toggle: V key)
   • Hides the video window while tracking stays active
   • Fusion 360 responds normally; saves GPU/CPU on rendering

5. PER-STEP TIMING
   • Time measured for: capture / mediapipe / gesture / pyautogui / hud / display
   • Summary logged every PERF_LOG_INTERVAL_S seconds (default 5s)

6. ENRICHED HUD
   • State badge: OPEN / FIST / LOST with colour
   • Confidence bar with enter/exit threshold markers
   • Confirm-frames progress and release-counter
   • Per-step timing (toggle: T key)

Keyboard controls
-----------------
  G — Toggle Fusion mode ON / OFF
  P — Toggle Performance Mode (resolution + FPS cap + minimal HUD)
  V — Toggle video display (tracking stays active)
  T — Toggle per-step timing overlay
  R — Emergency release (force-release all OS inputs)
  Q — Quit

Command:
  python src/main_fusion_v2.py
  python src/main_fusion_v2.py --no-display     # headless mode from start
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from typing import Optional

import cv2
import numpy as np
import pyautogui

from gestures.fist_detector import FistDetector, FistResult, FistState
from gestures.position_filter import PositionFilter
from utils.config import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_ID,
    CAMERA_WIDTH,
    FUSION_PERF_HEIGHT,
    FUSION_PERF_HUD_SKIP,
    FUSION_PERF_TARGET_FPS,
    FUSION_PERF_WIDTH,
    FUSION_POS_DEAD_ZONE,
    FUSION_POS_DRAG_KICKSTART_PX,
    FUSION_POS_MODIFIER_SETTLE_MS,
    FUSION_POS_OS_GAIN,
    FUSION_POS_SENSITIVITY,
)
from vision.hand_tracker import HandTracker, LandmarkData

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stark.fusion_v2")

# ---------------------------------------------------------------------------
# pyautogui global settings
# ---------------------------------------------------------------------------

pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0.005   # 5 ms inter-call gap (reduced to 0.0 in perf mode)

# ---------------------------------------------------------------------------
# Performance monitoring
# ---------------------------------------------------------------------------

PERF_LOG_INTERVAL_S: float = 5.0   # Log timing summary every N seconds


class PerfMonitor:
    """Accumulates per-step wall-clock times and logs averages periodically."""

    _STEPS = ("capture", "mediapipe", "gesture", "pyautogui", "hud", "display")

    def __init__(self, interval_s: float = PERF_LOG_INTERVAL_S) -> None:
        self._interval = interval_s
        self._last_log = time.perf_counter()
        self._counts: dict[str, int]   = {s: 0 for s in self._STEPS}
        self._totals: dict[str, float] = {s: 0.0 for s in self._STEPS}
        self._latest: dict[str, float] = {s: 0.0 for s in self._STEPS}

    def record(self, step: str, duration_s: float) -> None:
        self._counts[step] += 1
        self._totals[step] += duration_s
        self._latest[step]  = duration_s

    def maybe_log(self) -> None:
        now = time.perf_counter()
        if now - self._last_log < self._interval:
            return
        avg = {s: (self._totals[s] / max(self._counts[s], 1)) * 1000
               for s in self._STEPS}
        logger.info(
            "[PERF] capture=%.1fms  mediapipe=%.1fms  gesture=%.1fms  "
            "pyautogui=%.1fms  hud=%.1fms  display=%.1fms",
            avg["capture"], avg["mediapipe"], avg["gesture"],
            avg["pyautogui"], avg["hud"], avg["display"],
        )
        # Reset accumulators
        for s in self._STEPS:
            self._counts[s] = 0
            self._totals[s] = 0.0
        self._last_log = now

    def latest_ms(self, step: str) -> float:
        return self._latest[step] * 1000.0


# ---------------------------------------------------------------------------
# Position → Pixel delta computation  (unchanged from V1)
# ---------------------------------------------------------------------------

def _apply_dead_zone(offset: float, dead_zone: float) -> float:
    """Slope-continuation dead zone: no jump at threshold boundary."""
    abs_off = abs(offset)
    if abs_off < dead_zone:
        return 0.0
    sign = 1.0 if offset > 0.0 else -1.0
    return sign * (abs_off - dead_zone)


def _compute_pixel_delta(
    sx: float, sy: float,    # smoothed hand position [0, 1]
    dead_zone: float,
    sensitivity: float,
    os_gain: float,
) -> tuple[int, int, float, float]:
    """
    Convert smoothed hand position to pixel delta.

    Returns (pixel_dx, pixel_dy, raw_offset_x, raw_offset_y).
    raw_offset_* are the pre-dead-zone values for HUD display.
    """
    raw_x = sx - 0.5   # [-0.5, +0.5]
    raw_y = sy - 0.5

    eff_x = _apply_dead_zone(raw_x, dead_zone)
    eff_y = _apply_dead_zone(raw_y, dead_zone)

    effective_range = max(0.5 - dead_zone, 1e-6)
    norm_x = eff_x / effective_range
    norm_y = eff_y / effective_range

    px = norm_x * sensitivity * os_gain
    py = norm_y * sensitivity * os_gain

    return int(round(px)), int(round(py)), raw_x, raw_y


# ---------------------------------------------------------------------------
# Fusion OS input controller  (unchanged from V1, identical to V1)
# ---------------------------------------------------------------------------

class FusionPositionController:
    """
    Manages Shift + Middle Mouse Button state for Fusion 360 Free Orbit.
    Identical to V1; extracted here for self-containment.
    """

    def __init__(self) -> None:
        self._is_dragging: bool = False

    @property
    def is_dragging(self) -> bool:
        return self._is_dragging

    def start(self) -> None:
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
        if not self._is_dragging:
            return
        if pixel_dx == 0 and pixel_dy == 0:
            return   # skip: no movement → no pyautogui call
        pyautogui.moveRel(pixel_dx, pixel_dy, duration=0)

    def stop(self) -> None:
        if not self._is_dragging:
            return
        logger.info("Fusion STOP — releasing MMB + Shift.")
        pyautogui.mouseUp(button="middle")
        pyautogui.keyUp("shift")
        self._is_dragging = False

    def emergency_release(self) -> None:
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


# ---------------------------------------------------------------------------
# HUD colours & font
# ---------------------------------------------------------------------------

_FONT     = cv2.FONT_HERSHEY_SIMPLEX
_C_DARK   = (0, 0, 0)
_C_WHITE  = (255, 255, 255)
_C_GREY   = (160, 160, 160)
_C_CYAN   = (0, 230, 255)
_C_GREEN  = (60, 210, 60)
_C_RED    = (60, 60, 220)
_C_AMBER  = (0, 190, 255)        # Gold/amber for FIST state
_C_ORANGE = (30, 140, 255)       # Orange for intermediate confidence
_C_DIM    = (80,  80,  80)

# State-to-colour mapping
_STATE_COLOR = {
    FistState.OPEN: _C_GREY,
    FistState.FIST: _C_AMBER,
    FistState.LOST: _C_RED,
}
_STATE_LABEL = {
    FistState.OPEN: "OPEN",
    FistState.FIST: "FIST  ●",
    FistState.LOST: "LOST",
}


# ---------------------------------------------------------------------------
# HUD drawing
# ---------------------------------------------------------------------------

def draw_hud(
    frame: np.ndarray,
    fps: float,
    fist_result: FistResult,
    fusion_mode: bool,
    is_dragging: bool,
    pixel_dx: int,
    pixel_dy: int,
    raw_x: float,
    raw_y: float,
    sx: float,
    sy: float,
    perf_mode: bool,
    show_timing: bool,
    perf_monitor: PerfMonitor,
    hud_buf: np.ndarray,      # pre-allocated overlay buffer (same shape as frame)
) -> None:
    """
    Draw the V2 Fusion HUD.  Uses the pre-allocated hud_buf to avoid
    repeated frame.copy() allocations.

    Displayed information
    ---------------------
    • FPS + mode indicators
    • Fist state badge (OPEN / FIST / LOST) with colour
    • Confidence bar with ENTER/EXIT threshold markers
    • Confirm-frames progress / release counter
    • Hand position offsets and pixel delta
    • Key hints
    • Optional per-step timing (T key)
    """
    H, W = frame.shape[:2]

    # ── Background panel (reuse hud_buf to avoid allocation) ─────────
    np.copyto(hud_buf, frame)    # copy current frame into buffer
    panel_w, panel_h = 390, 230
    cv2.rectangle(hud_buf, (8, 8), (8 + panel_w, 8 + panel_h), _C_DARK, -1)
    cv2.addWeighted(hud_buf, 0.65, frame, 0.35, 0, frame)

    y = 30

    # ── Row 1: FPS + performance mode ────────────────────────────────
    perf_tag = "  [PERF]" if perf_mode else ""
    cv2.putText(frame, f"FPS: {fps:.1f}{perf_tag}", (16, y),
                _FONT, 0.56, _C_CYAN, 2, cv2.LINE_AA)
    y += 26

    # ── Row 2: Fusion mode status ─────────────────────────────────────
    if fusion_mode:
        fmode_str = "ON  (G: off)"
        fmode_col = _C_GREEN
    else:
        fmode_str = "OFF (G: on)"
        fmode_col = _C_RED
    cv2.putText(frame, f"Fusion: {fmode_str}", (16, y),
                _FONT, 0.50, fmode_col, 1, cv2.LINE_AA)
    y += 20

    # Control line
    ctrl_str = "Shift+MMB HELD" if is_dragging else "—"
    ctrl_col  = _C_AMBER if is_dragging else _C_DIM
    cv2.putText(frame, f"Control: {ctrl_str}", (16, y),
                _FONT, 0.46, ctrl_col, 1, cv2.LINE_AA)
    y += 22

    # ── Divider ───────────────────────────────────────────────────────
    cv2.line(frame, (16, y), (8 + panel_w - 8, y), _C_DIM, 1)
    y += 10

    # ── Row: State badge ──────────────────────────────────────────────
    state_label = _STATE_LABEL[fist_result.state]
    state_color = _STATE_COLOR[fist_result.state]
    cv2.putText(frame, f"State: {state_label}", (16, y),
                _FONT, 0.62, state_color, 2, cv2.LINE_AA)
    y += 24

    # ── Row: Confidence bar ───────────────────────────────────────────
    bar_x, bar_y = 16, y
    bar_w, bar_h = 260, 12
    conf         = fist_result.confidence

    # Background
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (40, 40, 40), -1)
    # Fill
    fill_w = int(conf * bar_w)
    bar_fill_col = _C_AMBER if fist_result.state == FistState.FIST else (
        _C_GREEN if conf >= FUSION_POS_DEAD_ZONE else _C_GREY)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                      bar_fill_col, -1)
    # Threshold markers
    enter_x = bar_x + int(0.65 * bar_w)
    exit_x  = bar_x + int(0.40 * bar_w)
    cv2.line(frame, (enter_x, bar_y - 2), (enter_x, bar_y + bar_h + 2), _C_GREEN, 1)
    cv2.line(frame, (exit_x,  bar_y - 2), (exit_x,  bar_y + bar_h + 2), _C_RED,   1)
    # Value text
    cv2.putText(frame, f"conf: {conf:.2f}", (bar_x + bar_w + 8, bar_y + 10),
                _FONT, 0.43, _C_WHITE, 1, cv2.LINE_AA)
    y += bar_h + 10

    # ── Row: confirm / release counters ──────────────────────────────
    from utils.config import FIST_CONFIRM_FRAMES, FIST_RELEASE_FRAMES
    cf = fist_result.confirm_frames
    rf = fist_result.release_frames
    cv2.putText(
        frame,
        f"confirm: {cf}/{FIST_CONFIRM_FRAMES}   release: {rf}/{FIST_RELEASE_FRAMES}",
        (16, y), _FONT, 0.44, _C_GREY, 1, cv2.LINE_AA,
    )
    y += 20

    # ── Divider ───────────────────────────────────────────────────────
    cv2.line(frame, (16, y), (8 + panel_w - 8, y), _C_DIM, 1)
    y += 10

    # ── Hand position ─────────────────────────────────────────────────
    cv2.putText(
        frame,
        f"Pos: raw({raw_x:+.3f},{raw_y:+.3f})  DZ={FUSION_POS_DEAD_ZONE:.2f}",
        (16, y), _FONT, 0.43, _C_WHITE, 1, cv2.LINE_AA,
    )
    y += 18
    cv2.putText(
        frame,
        f"Smoothed: ({sx - 0.5:+.3f}, {sy - 0.5:+.3f})",
        (16, y), _FONT, 0.43, _C_GREY, 1, cv2.LINE_AA,
    )
    y += 18
    delta_col = _C_AMBER if (pixel_dx != 0 or pixel_dy != 0) else _C_DIM
    cv2.putText(
        frame,
        f"Delta px: dx={pixel_dx:+4d}  dy={pixel_dy:+4d}",
        (16, y), _FONT, 0.44, delta_col, 1, cv2.LINE_AA,
    )
    y += 18

    # ── Per-step timing (optional) ────────────────────────────────────
    if show_timing:
        t_str = (
            f"[t] cap={perf_monitor.latest_ms('capture'):.1f}ms  "
            f"mp={perf_monitor.latest_ms('mediapipe'):.1f}ms  "
            f"gest={perf_monitor.latest_ms('gesture'):.1f}ms  "
            f"pag={perf_monitor.latest_ms('pyautogui'):.1f}ms  "
            f"hud={perf_monitor.latest_ms('hud'):.1f}ms"
        )
        cv2.putText(frame, t_str, (16, y), _FONT, 0.38, _C_DIM, 1, cv2.LINE_AA)
        y += 16

    # ── Dead-zone indicator (bottom-right) ────────────────────────────
    _draw_dead_zone_indicator(frame, sx, sy, raw_x, raw_y)

    # ── Key hints (bottom bar) ────────────────────────────────────────
    cv2.putText(
        frame,
        "[G] Fusion  [P] Perf  [V] Display  [T] Timing  [R] Emergency  [Q] Quit",
        (12, H - 12), _FONT, 0.38, _C_DIM, 1, cv2.LINE_AA,
    )


def _draw_dead_zone_indicator(
    frame: np.ndarray,
    sx: float,
    sy: float,
    raw_x: float,
    raw_y: float,
) -> None:
    """Small position indicator in the bottom-right corner."""
    H, W = frame.shape[:2]
    cx, cy = W - 80, H - 80
    r_outer = 60
    r_dz    = int(r_outer * FUSION_POS_DEAD_ZONE / 0.5)

    cv2.circle(frame, (cx, cy), r_dz,    (100, 100, 100), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r_outer, (60,  60,  60),  1, cv2.LINE_AA)
    cv2.line(frame, (cx - r_outer, cy), (cx + r_outer, cy), (50, 50, 50), 1)
    cv2.line(frame, (cx, cy - r_outer), (cx, cy + r_outer), (50, 50, 50), 1)

    # Raw position (grey dot)
    dot_rx = int(cx + raw_x * r_outer * 2)
    dot_ry = int(cy + raw_y * r_outer * 2)
    cv2.circle(frame, (dot_rx, dot_ry), 3, (80, 80, 80), -1, cv2.LINE_AA)

    # Smoothed position (amber dot)
    sx_off = sx - 0.5
    sy_off = sy - 0.5
    dot_sx = int(cx + sx_off * r_outer * 2)
    dot_sy = int(cy + sy_off * r_outer * 2)
    in_dz  = math.hypot(sx_off, sy_off) < FUSION_POS_DEAD_ZONE
    dot_col = (80, 80, 80) if in_dz else _C_AMBER
    cv2.circle(frame, (dot_sx, dot_sy), 5, dot_col, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def _open_camera(cam_id: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera #{cam_id}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS,          fps)
    actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info(
        "Camera opened — requested %dx%d@%dfps, got %dx%d@%.0ffps",
        width, height, fps, actual_w, actual_h, actual_fps,
    )
    return cap


def _reopen_camera(
    cap: cv2.VideoCapture, cam_id: int, width: int, height: int, fps: int
) -> cv2.VideoCapture:
    """Release and reopen the camera at a new resolution."""
    cap.release()
    return _open_camera(cam_id, width, height, fps)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main(start_no_display: bool = False) -> None:
    logger.info("=== StarkHand Fusion V2 ===")

    # ── State ──────────────────────────────────────────────────────────
    fusion_mode : bool = False
    perf_mode   : bool = False
    show_video  : bool = not start_no_display
    show_timing : bool = False
    frame_count : int  = 0

    # ── Camera ────────────────────────────────────────────────────────
    cap = _open_camera(CAMERA_ID, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)

    # ── Components ────────────────────────────────────────────────────
    tracker     = HandTracker()
    fist_det    = FistDetector()
    pos_filter  = PositionFilter()
    controller  = FusionPositionController()
    perf_mon    = PerfMonitor()

    # ── FPS tracking ──────────────────────────────────────────────────
    start_time  = time.perf_counter()
    prev_time   = start_time
    fps_ema     : float = 0.0

    # ── Hand position state ───────────────────────────────────────────
    sx: float = 0.5
    sy: float = 0.5

    # ── HUD buffer (allocated once, reused every frame) ───────────────
    # Will be reallocated on first frame (shape unknown until then).
    hud_buf: Optional[np.ndarray] = None

    logger.info(
        "G=Fusion  P=PerfMode  V=Display  T=Timing  R=Emergency  Q=Quit"
    )

    try:
        while True:
            loop_start = time.perf_counter()

            # ── 1. Frame capture ──────────────────────────────────────
            t0 = time.perf_counter()
            ret, raw_frame = cap.read()
            perf_mon.record("capture", time.perf_counter() - t0)

            if not ret or raw_frame is None:
                logger.warning("Dropped frame — skipping.")
                continue

            # Allocate HUD buffer on first valid frame (or after resolution change)
            if hud_buf is None or hud_buf.shape != raw_frame.shape:
                hud_buf = np.empty_like(raw_frame)

            # ── 2. MediaPipe inference ────────────────────────────────
            t1 = time.perf_counter()
            timestamp_ms  = int((time.perf_counter() - start_time) * 1000)
            display_frame, landmark_data = tracker.process_and_draw(
                raw_frame, timestamp_ms
            )
            perf_mon.record("mediapipe", time.perf_counter() - t1)

            # ── 3. Fist detection ─────────────────────────────────────
            t2 = time.perf_counter()
            fist_result: FistResult = fist_det.update(landmark_data)

            # Position filter: update on any detected frame, reset on loss
            if landmark_data is not None:
                # Use landmark 9 (Middle MCP) as the hand position reference
                # — stable, central, visible even in fist
                lm9  = landmark_data.get(9)
                sx, sy = pos_filter.update(lm9.x, lm9.y)
            else:
                pos_filter.reset()
                sx, sy = 0.5, 0.5   # neutral centre

            # Pixel delta (computed always, used only when FIST + fusion_mode)
            pixel_dx, pixel_dy, raw_x, raw_y = _compute_pixel_delta(
                sx, sy,
                dead_zone=FUSION_POS_DEAD_ZONE,
                sensitivity=FUSION_POS_SENSITIVITY,
                os_gain=FUSION_POS_OS_GAIN,
            )
            perf_mon.record("gesture", time.perf_counter() - t2)

            # ── 4. Fusion 360 control ─────────────────────────────────
            t3 = time.perf_counter()
            if fusion_mode:
                if fist_result.state == FistState.FIST:
                    if fist_result.just_activated:
                        controller.start()
                    else:
                        controller.move(pixel_dx, pixel_dy)
                else:
                    # OPEN or LOST → release if dragging
                    if fist_result.just_released or fist_result.state == FistState.LOST:
                        if controller.is_dragging:
                            controller.stop()
            else:
                if controller.is_dragging:
                    controller.stop()
            perf_mon.record("pyautogui", time.perf_counter() - t3)

            # ── 5. FPS ────────────────────────────────────────────────
            now       = time.perf_counter()
            raw_fps   = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            fps_ema   = 0.1 * raw_fps + 0.9 * fps_ema

            # ── 6. HUD ────────────────────────────────────────────────
            t4 = time.perf_counter()
            skip_hud = (
                perf_mode
                and FUSION_PERF_HUD_SKIP > 1
                and (frame_count % FUSION_PERF_HUD_SKIP) != 0
            )
            if not skip_hud and show_video:
                draw_hud(
                    display_frame, fps_ema, fist_result,
                    fusion_mode, controller.is_dragging,
                    pixel_dx, pixel_dy, raw_x, raw_y, sx, sy,
                    perf_mode, show_timing, perf_mon, hud_buf,
                )
            perf_mon.record("hud", time.perf_counter() - t4)

            # ── 7. Display ────────────────────────────────────────────
            t5 = time.perf_counter()
            if show_video:
                cv2.imshow("StarkHand — Fusion V2", display_frame)
            else:
                # Headless: still need waitKey to process events
                # Show a minimal status window instead of closing completely
                if frame_count % 30 == 0:   # update status every 30 frames
                    status = np.zeros((80, 400, 3), dtype=np.uint8)
                    s_col  = _C_AMBER if fist_result.state == FistState.FIST else _C_GREY
                    cv2.putText(
                        status,
                        f"StarkHand V2 [headless]  FPS:{fps_ema:.0f}  "
                        f"{_STATE_LABEL[fist_result.state]}",
                        (10, 45), _FONT, 0.50, s_col, 1, cv2.LINE_AA,
                    )
                    cv2.imshow("StarkHand — Fusion V2", status)
            perf_mon.record("display", time.perf_counter() - t5)

            # ── 8. Key handling ───────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q')):
                break

            elif key in (ord('g'), ord('G')):
                fusion_mode = not fusion_mode
                if not fusion_mode:
                    controller.stop()
                logger.info("Fusion mode: %s", "ON" if fusion_mode else "OFF")

            elif key in (ord('p'), ord('P')):
                perf_mode = not perf_mode
                logger.info("Performance mode: %s", "ON" if perf_mode else "OFF")
                if perf_mode:
                    # Switch to lower resolution
                    cap = _reopen_camera(
                        cap, CAMERA_ID,
                        FUSION_PERF_WIDTH, FUSION_PERF_HEIGHT,
                        FUSION_PERF_TARGET_FPS,
                    )
                    pyautogui.PAUSE = 0.0
                    logging.getLogger().setLevel(logging.WARNING)
                else:
                    # Restore full resolution
                    cap = _reopen_camera(
                        cap, CAMERA_ID, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS
                    )
                    pyautogui.PAUSE = 0.005
                    logging.getLogger().setLevel(logging.INFO)
                hud_buf = None   # invalidate buffer — shape will change
                pos_filter.reset()
                fist_det.reset()

            elif key in (ord('v'), ord('V')):
                show_video = not show_video
                logger.info("Video display: %s", "ON" if show_video else "OFF")

            elif key in (ord('t'), ord('T')):
                show_timing = not show_timing

            elif key in (ord('r'), ord('R')):
                controller.emergency_release()
                fusion_mode = False
                fist_det.reset()
                pos_filter.reset()
                logger.warning("Emergency release triggered by user (R key).")

            # ── 9. FPS cap (Performance Mode) ─────────────────────────
            if perf_mode:
                target_period = 1.0 / FUSION_PERF_TARGET_FPS
                elapsed       = time.perf_counter() - loop_start
                sleep_time    = target_period - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)

            # ── 10. Periodic perf logging ─────────────────────────────
            perf_mon.maybe_log()

            frame_count += 1

    except pyautogui.FailSafeException:
        logger.warning("pyautogui FAILSAFE triggered (mouse moved to corner).")
        controller.emergency_release()

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received.")

    finally:
        logger.info("Shutting down — releasing all OS inputs…")
        controller.emergency_release()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        logger.info("=== StarkHand Fusion V2 stopped cleanly ===")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="StarkHand — Fusion 360 Gesture Control V2",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Start in headless mode (tracking active, no video window).",
    )
    args = parser.parse_args()
    main(start_no_display=args.no_display)
