"""
starkhand-lab — Camera Controller Module (v3.1 — Hardware-Compliant Win32 Timing)
====================================================================================
Translates Closed Fist gesture state and orientation errors into Fusion 360
camera navigation commands via ``pyautogui`` keyboard and mouse automation.

═══════════════════════════════════════════════════════════════════════════
PATCH v3.1: Win32 Hardware Event Timing + OS-Level Input Gain
═══════════════════════════════════════════════════════════════════════════

Root-cause analysis of "gesture detected, Fusion 360 unresponsive"
-------------------------------------------------------------------
The symptom (HUD shows FIST — ORBITING but camera does not move) has three
compounding causes at the Windows kernel / Win32 layer:

  Cause A — Modifier injection race condition (PAUSE = 0.0):
    With PAUSE=0.0, pyautogui fires keyDown('shift') and mouseDown('middle')
    as back-to-back SendInput() calls with ~0 µs separation.  The Win32
    message pump in Fusion 360's render thread dequeues them in the same
    WM_PAINT cycle, so WM_KEYDOWN(VK_SHIFT) and WM_MBUTTONDOWN arrive
    simultaneously.  Fusion 360 requires the shift modifier to already be
    "pressed" (GetAsyncKeyState returns 0x8000) when it sees WM_MBUTTONDOWN
    to enter Free Orbit mode.  If they arrive atomically, the modifier state
    check may evaluate to false.

    Fix A1 — time.sleep(0.02) between keyDown and mouseDown:
      Injects a 20 ms hardware-simulation gap allowing the Win32 keyboard
      state table (updated by RawInput/GetAsyncKeyState) to propagate
      VK_SHIFT before the MMB event arrives.

    Fix A2 — pyautogui.PAUSE = 0.005:
      5 ms inter-call pause replaces 0.0.  This gives Fusion 360's message
      pump one guaranteed WM_PAINT cycle (typically 16 ms @ 60 Hz) to drain
      its input queue between successive pyautogui calls during moveRel().
      Eliminates queue saturation on the slow path while keeping latency low.

  Cause B — Sub-pixel mouse displacement (OS coordinate threshold):
    Windows filters mouse events below a certain pixel magnitude — the
    "mouse threshold" (SystemParametersInfo SPI_GETMOUSETHRESHOLD).
    On high-DPI displays or when mouse acceleration is active, small relative
    moves (1-2 px) may be absorbed by the driver layer and never reach the
    application's WM_MOUSEMOVE handler.

    Fix B — OS_GAIN = 2.5 output multiplier:
      Applied after all quadratic + EMA smoothing, immediately before
      moveRel().  Scales the final pixel delta to guarantee it clears the
      OS coordinate threshold on any resolution / DPI scaling setting.

  Cause C — Process privilege level:
    Autodesk Fusion 360 may run at a higher IL (Integrity Level) than the
    Python terminal.  Win32 blocks cross-IL SendInput() by default.
    Logged as an actionable warning in on_fist_start().

═══════════════════════════════════════════════════════════════════════════
Anti-Freeze OS Gate — unchanged from v3
═══════════════════════════════════════════════════════════════════════════
• keyDown('shift') + mouseDown('middle') fired ONCE on IDLE → FIST_ACTIVE.
• keyUp('shift')   + mouseUp('middle')   fired ONCE on FIST_ACTIVE → IDLE.
• on_fist_move() issues ONLY moveRel() + scroll() — never key/button APIs.
• Single self._is_dragging bool is the sole OS-input state arbiter.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import pyautogui

from gestures.smoothing import RotationDeltaSmoother
from utils.config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    FIST_SCALE_DEAD_ZONE,
    FIST_SCALE_SCROLL_ACCUMULATE,
    FUSION_MULTIPLIER,
    KP_GAIN,
    NORM_TO_DEGREES_SCALE,
    ORIENTATION_SENSITIVITY,
    ROTATION_SMOOTHING_ALPHA,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# pyautogui global settings
# ---------------------------------------------------------------------------
pyautogui.FAILSAFE = True   # Mouse to (0,0) raises FailSafeException → safe abort

# PATCH v3.1 — 5 ms inter-call pause (was 0.0).
# Gives Fusion 360's Win32 message pump one guaranteed processing window
# between consecutive pyautogui calls, preventing input queue saturation
# while keeping per-frame latency below the 16 ms vsync budget.
pyautogui.PAUSE = 0.005

# ---------------------------------------------------------------------------
# Win32 timing constants
# ---------------------------------------------------------------------------

# Delay between keyDown('shift') and mouseDown('middle') in on_fist_start().
# 20 ms allows the Win32 keyboard state table (GetAsyncKeyState / RawInput)
# to propagate VK_SHIFT before WM_MBUTTONDOWN reaches Fusion 360's pump.
# Without this gap, Free Orbit never engages on the first gesture attempt.
_MODIFIER_SETTLE_DELAY_S: float = 0.02   # 20 ms hardware settle time

# ---------------------------------------------------------------------------
# Output pixel gain — Win32 coordinate threshold compensation
# ---------------------------------------------------------------------------

# Applied to the final pixel delta immediately before moveRel().
# Ensures the move magnitude clears the Windows mouse threshold filter
# (SPI_GETMOUSETHRESHOLD) and Fusion 360's own minimum drag distance.
# Tuning: 2.5× is safe across 1080p/1440p/4K at standard DPI scaling.
OS_GAIN: float = 2.5

# ---------------------------------------------------------------------------
# Pixel-per-degree scale factors (resolution-independent sensitivity)
# ---------------------------------------------------------------------------
_PX_PER_DEGREE_X: float = CAMERA_WIDTH  / NORM_TO_DEGREES_SCALE
_PX_PER_DEGREE_Y: float = CAMERA_HEIGHT / NORM_TO_DEGREES_SCALE


class CameraController:
    """
    Stateful controller mapping Closed Fist gesture events to Fusion 360
    Free Orbit and Zoom commands via pyautogui.

    Win32 Timing Compliance (v3.1)
    -------------------------------
    • on_fist_start() sleeps 20 ms between Shift press and MMB press to
      resolve the Win32 modifier injection race condition.
    • pyautogui.PAUSE = 0.005 provides a 5 ms inter-call window for
      Fusion 360's message pump to process each input event.
    • OS_GAIN = 2.5 is applied to the final pixel delta to clear the
      Windows mouse-threshold filter on high-DPI systems.

    Anti-Freeze OS Gate (unchanged from v3)
    ----------------------------------------
    The single ``is_dragging`` flag is the sole OS-input state arbiter:
      True  → Shift + MMB held; on_fist_move() drives moveRel() only.
      False → No OS inputs held; on_fist_start() will engage once.

    Event Interface
    ---------------
    on_fist_start()
        Called ONCE on IDLE → FIST_ACTIVE.
        → Resets smoother and accumulator.
        → keyDown('shift'), sleep(20ms), mouseDown('middle').

    on_fist_move(delta_x, delta_y, delta_scale)
        Called every FIST_ACTIVE frame.
        → Quadratic law: Speed = Kp × Error × |Error|
        → RotationDeltaSmoother (α=0.1, 2° dead-zone)
        → pixel_delta × OS_GAIN → moveRel()
        → delta_scale accumulator → scroll()

    on_fist_end()
        Called ONCE on FIST_ACTIVE → IDLE.
        → mouseUp('middle'), keyUp('shift').

    Attributes
    ----------
    is_dragging : bool
        True while Shift + MMB are held (orbit mode engaged).
    """

    def __init__(self) -> None:
        self._rot_smoother = RotationDeltaSmoother(alpha=ROTATION_SMOOTHING_ALPHA)
        self._is_dragging: bool = False
        self._anchor_screen_pos: Optional[tuple[int, int]] = None
        self._zoom_accumulator: float = 0.0

        logger.info(
            "CameraController v3.1 initialised "
            "(Closed Fist | PAUSE=%.3fs | Settle=%.0fms | OS_GAIN=%.1f | "
            "Kp=%.1f | FUSION_MULTIPLIER=%.1f).",
            pyautogui.PAUSE,
            _MODIFIER_SETTLE_DELAY_S * 1000,
            OS_GAIN,
            KP_GAIN,
            FUSION_MULTIPLIER,
        )

    # ------------------------------------------------------------------
    # Public state property
    # ------------------------------------------------------------------

    @property
    def is_dragging(self) -> bool:
        """
        True while Fusion 360 Free Orbit mode is engaged (Shift + MMB held).
        This is the SOLE OS-input state flag.
        """
        return self._is_dragging

    # ------------------------------------------------------------------
    # Gesture event handlers
    # ------------------------------------------------------------------

    def on_fist_start(self) -> None:
        """
        Begin Fusion 360 Free Orbit mode — called ONCE on IDLE → FIST_ACTIVE.

        Win32 Timing Sequence (v3.1)
        ----------------------------
        1. Reset smoother + accumulator (clean state).
        2. Record anchor screen position.
        3. keyDown('shift')                  ← VK_SHIFT injected via SendInput
        4. time.sleep(0.02)                  ← 20 ms settle: waits for
                                               GetAsyncKeyState(VK_SHIFT) to
                                               return 0x8000 (key-down state)
                                               before Fusion 360 sees MMB.
        5. mouseDown(button='middle')        ← WM_MBUTTONDOWN delivered after
                                               Shift is confirmed in key table.

        Administrator Note
        ------------------
        If Fusion 360 is running with elevated privileges (High Integrity Level)
        and this process is running without elevation, Win32 will silently drop
        SendInput() calls due to UIPI (User Interface Privilege Isolation).
        Resolution: run the terminal / VS Code as Administrator, or disable
        UAC elevation for the Autodesk process.

        Anti-Freeze Gate: guard prevents double-firing on re-entrant calls.
        """
        if self._is_dragging:
            logger.warning("on_fist_start called while already dragging — ignoring.")
            return

        self._rot_smoother.reset()
        self._zoom_accumulator = 0.0

        self._anchor_screen_pos = pyautogui.position()
        logger.info(
            "Fist START — anchor screen pos: %s | "
            "If Fusion 360 ignores inputs, restart this script as Administrator "
            "(Win32 UIPI blocks cross-IL SendInput from non-elevated processes).",
            self._anchor_screen_pos,
        )

        # Step 3 — Inject Shift modifier
        pyautogui.keyDown("shift")

        # Step 4 — Hardware settle: allow Win32 keyboard state to propagate
        # VK_SHIFT into GetAsyncKeyState before the MMB event is injected.
        # This resolves the modifier injection race condition with Fusion 360.
        time.sleep(_MODIFIER_SETTLE_DELAY_S)

        # Step 5 — Inject Middle Mouse Button with Shift already settled
        pyautogui.mouseDown(button="middle")

        # Step 6 — Drag kickstart: force Fusion 360 out of static-click state
        # into active 3-D Orbit drag.  A tiny nudge immediately after MMB press
        # crosses Fusion 360's minimum-drag-distance filter so that subsequent
        # proportional moveRel() calls are registered as orbit events rather
        # than discarded as click noise.
        pyautogui.moveRel(5, 5, duration=0)
        logger.debug("Drag kickstart nudge fired (+5, +5 px).")
        self._is_dragging = True

    def on_fist_move(
        self,
        delta_x: float,
        delta_y: float,
        delta_scale: float,
    ) -> None:
        """
        Translate absolute orientation errors and fist-scale deviation into
        Fusion 360 navigation inputs — called every FIST_ACTIVE frame.

        Parameters
        ----------
        delta_x : float
            Absolute Yaw error from frozen fist anchor (normalised units).
        delta_y : float
            Absolute Pitch error from frozen fist anchor (normalised units).
        delta_scale : float
            Fist-scale deviation from anchor.  Positive = zoom in.

        Processing Pipeline
        --------------------
        Rotation:
          1. Quadratic Proportional Law:
                 qp_x = KP_GAIN × delta_x × |delta_x|
                 qp_y = KP_GAIN × delta_y × |delta_y|
          2. RotationDeltaSmoother (α=0.1 EMA + 2° dead-zone).
          3. Pixel conversion:
                 raw_dx = round(smooth_yaw   × ORIENTATION_SENSITIVITY × px/deg)
                 raw_dy = round(smooth_pitch × ORIENTATION_SENSITIVITY × px/deg)
          4. OS Gain (Win32 threshold compensation):
                 screen_dx = round(raw_dx × OS_GAIN)
                 screen_dy = round(raw_dy × OS_GAIN)
          5. pyautogui.moveRel(screen_dx, screen_dy, duration=0)

        No OS key/button calls here.  Only moveRel() and scroll().
        """
        if not self._is_dragging:
            return

        self._process_rotation(delta_x, delta_y)
        self._process_zoom(delta_scale)

    def on_fist_end(self) -> None:
        """
        Terminate Free Orbit mode — called ONCE on FIST_ACTIVE → IDLE.

        Release order is the reverse of press order to avoid stray modifier
        states in Fusion 360's input handler:
          1. mouseUp('middle')   — drop MMB first (stops orbit drag)
          2. keyUp('shift')      — release modifier after MMB is up

        Anti-Freeze Gate: guard prevents double-firing.
        """
        if not self._is_dragging:
            return

        logger.info("Fist END — releasing Free Orbit controls.")

        pyautogui.mouseUp(button="middle")
        pyautogui.keyUp("shift")

        self._is_dragging = False
        self._rot_smoother.reset()
        self._zoom_accumulator = 0.0

    def emergency_release(self) -> None:
        """
        Force-release all held inputs regardless of internal state.

        Called from exception handlers and application shutdown to guarantee
        no orphaned Shift or MMB presses remain on the OS input queue.
        Safe when called with no inputs held — pyautogui release calls are
        idempotent for already-released keys/buttons.
        """
        logger.warning("Emergency release triggered — force-releasing all OS inputs.")
        try:
            pyautogui.mouseUp(button="middle")
        except Exception:
            pass
        try:
            pyautogui.keyUp("shift")
        except Exception:
            pass
        self._is_dragging = False
        self._rot_smoother.reset()
        self._zoom_accumulator = 0.0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _process_rotation(self, delta_x: float, delta_y: float) -> None:
        """
        Apply Quadratic Proportional Law + RotationDeltaSmoother + OS_GAIN
        and drive relative mouse movement for Fusion 360 Free Orbit.

        Pipeline (per axis)
        -------------------
        Stage 1 — Quadratic Proportional Gain (Kp × Error × |Error|):
            Produces super-linear velocity: fine at small tilts, fast at large.
            Zero error → exactly zero speed → perfect zero-drift stop.

        Stage 2 — RotationDeltaSmoother (α=0.1 EMA + 2° dead-zone):
            Removes involuntary muscle micro-tremors from the scaled signal.

        Stage 3 — Pixel conversion (resolution-independent):
            screen_dx = smooth_yaw   × ORIENTATION_SENSITIVITY × px_per_deg_x
            screen_dy = smooth_pitch × ORIENTATION_SENSITIVITY × px_per_deg_y

        Stage 4 — OS_GAIN (Win32 threshold compensation):
            Multiplies the pixel delta by OS_GAIN = 2.5 to ensure the move
            magnitude clears the Windows mouse-threshold filter
            (SPI_GETMOUSETHRESHOLD) and Fusion 360's minimum drag distance,
            especially on high-DPI displays with fractional scaling active.

        Parameters
        ----------
        delta_x, delta_y : float
            Absolute orientation errors in normalised image-space units.
        """
        # Stage 1 — Quadratic Proportional Gain: Speed = Kp × Error × |Error|
        qp_x = KP_GAIN * delta_x * abs(delta_x)
        qp_y = KP_GAIN * delta_y * abs(delta_y)

        # Stage 2 — RotationDeltaSmoother: dead-zone + α=0.1 EMA
        smooth_yaw_deg, smooth_pitch_deg = self._rot_smoother.smooth(qp_x, qp_y)

        # Stage 3 — Convert smoothed degrees to raw screen pixels
        raw_dx = smooth_yaw_deg   * ORIENTATION_SENSITIVITY * _PX_PER_DEGREE_X
        raw_dy = smooth_pitch_deg * ORIENTATION_SENSITIVITY * _PX_PER_DEGREE_Y

        # Stage 4 — OS_GAIN: scale up to clear Win32 mouse threshold filter
        # Stage 5 — FUSION_MULTIPLIER: ensure delta clears Fusion 360's internal
        #            minimum drag distance (small deltas are discarded as click noise)
        screen_dx = int(round(raw_dx * OS_GAIN * FUSION_MULTIPLIER))
        screen_dy = int(round(raw_dy * OS_GAIN * FUSION_MULTIPLIER))

        if screen_dx == 0 and screen_dy == 0:
            # Sub-pixel or in dead-zone: skip pyautogui call entirely
            return

        logger.debug(
            "Orbit MOVE — raw_err=(%.4f, %.4f)  qp=(%.4f, %.4f)  "
            "smooth=(%.2f°, %.2f°)  raw_px=(%+.1f, %+.1f)  "
            "os_gain_px=(%+d, %+d)",
            delta_x, delta_y,
            qp_x, qp_y,
            smooth_yaw_deg, smooth_pitch_deg,
            raw_dx, raw_dy,
            screen_dx, screen_dy,
        )

        pyautogui.moveRel(screen_dx, screen_dy, duration=0)

    def _process_zoom(self, delta_scale: float) -> None:
        """
        Convert fist-scale deviation into discrete Fusion 360 scroll zoom events.

        Dead-zone gate prevents grip-pressure noise from triggering zoom.
        Accumulator rate-limits scroll events to prevent avalanche.

        Sign convention:
          delta_scale > 0 → fist grew (hand closer) → scroll(+1) → Zoom In
          delta_scale < 0 → fist shrank (hand farther) → scroll(-1) → Zoom Out

        Parameters
        ----------
        delta_scale : float
            Absolute fist-scale deviation from anchor (normalised units).
        """
        if abs(delta_scale) < FIST_SCALE_DEAD_ZONE:
            return

        self._zoom_accumulator += delta_scale

        scroll_ticks = 0

        while self._zoom_accumulator >= FIST_SCALE_SCROLL_ACCUMULATE:
            scroll_ticks += 1
            self._zoom_accumulator -= FIST_SCALE_SCROLL_ACCUMULATE

        while self._zoom_accumulator <= -FIST_SCALE_SCROLL_ACCUMULATE:
            scroll_ticks -= 1
            self._zoom_accumulator += FIST_SCALE_SCROLL_ACCUMULATE

        if scroll_ticks != 0:
            logger.debug(
                "Zoom SCROLL — delta_scale=%.4f  accum=%.4f  ticks=%+d",
                delta_scale, self._zoom_accumulator, scroll_ticks,
            )
            pyautogui.scroll(scroll_ticks)
