"""
starkhand-lab — Application Entry Point (v3 — Closed Fist / Poing Fermé)
=========================================================================
Ties together all subsystems into a real-time execution loop:

    Camera Capture → Hand Tracking → Gesture Detection
        → Camera Control → HUD Rendering → Display

System Architecture Diagram
----------------------------
┌─────────────────────────────────────────────────────┐
│                     main.py                         │
│                                                     │
│  ┌──────────┐    ┌─────────────┐    ┌───────────┐  │
│  │ OpenCV   │───▶│ HandTracker │───▶│ Gesture   │  │
│  │ Capture  │    │  (vision)   │    │ Detector  │  │
│  └──────────┘    └─────────────┘    └─────┬─────┘  │
│                                           │         │
│                                    GestureResult    │
│                                           │         │
│                                    ┌──────▼──────┐  │
│                                    │  Camera     │  │
│                                    │ Controller  │  │
│                                    │ (pyautogui) │  │
│                                    └─────────────┘  │
│                                                     │
│  ┌──────────────────────────────────────────────┐   │
│  │           HUD Overlay (OpenCV draw)          │   │
│  │  • Skeleton  • IBB box  • State badge        │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘

v3 Changes
----------
• GestureState.GRAB renamed to GestureState.FIST_ACTIVE throughout.
• Event routing updated: on_grab_start/move/end → on_fist_start/move/end.
• HUD state badge updated: "GRAB — ROTATING" → "FIST — ORBITING".
• Orientation vector visualisation now uses the rigid triangle V = mid(L5,L17)−L0.
• HUD colour for FIST_ACTIVE state updated to a vivid electric blue-cyan.

HUD Elements
-------------
• Hand skeleton (MediaPipe default style)
• Interaction Bounding Box (IBB) — cyan rectangle centred on frame
• State badge — top-left corner, colour-coded:
    IDLE              → grey text
    FIST – ORBITING   → electric cyan text with glow box
• FPS counter — bottom-right corner
• Orientation vector arrow when FIST_ACTIVE
• 'Q' to quit reminder — bottom-left corner

Performance Notes
-----------------
• HandTracker.process_and_draw() consolidates inference + annotation in one
  pass to avoid double-inference per frame.
• pyautogui.PAUSE = 0.0 (set in camera_controller) ensures no inter-call
  sleep serialises the event dispatch.
• OpenCV waitKey(1) yields minimum ~1 ms per iteration.  Actual FPS is
  bounded by camera fps and MediaPipe latency.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Path setup — allow src/ to be the root for intra-project imports
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from control.camera_controller import CameraController
from gestures.gesture_detector import GestureDetector, GestureState
from utils.config import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_ID,
    CAMERA_WIDTH,
    IBB_COLOR,
    IBB_HEIGHT,
    IBB_WIDTH,
    KP_GAIN,
)
from vision.hand_tracker import HandTracker

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("starkhand.main")


# ---------------------------------------------------------------------------
# HUD rendering constants
# ---------------------------------------------------------------------------

# Colour palette (BGR)
HUD_COLOR_IDLE    = (180, 180, 180)   # Light grey
HUD_COLOR_FIST    = (255, 200,   0)   # Electric amber / Iron Man gold
HUD_COLOR_ACCENT  = (255, 220,   0)   # Gold accent (IBB, vector)
HUD_COLOR_FPS     = (100, 255, 100)   # Soft green
HUD_COLOR_QUIT    = ( 80,  80,  80)   # Dark grey hint text
HUD_COLOR_OVERLAY = ( 10,  10,  20)   # Near-black overlay panel

# Font
HUD_FONT        = cv2.FONT_HERSHEY_SIMPLEX
HUD_FONT_SCALE  = 0.65
HUD_THICKNESS   = 2
HUD_LINE        = cv2.LINE_AA


# ---------------------------------------------------------------------------
# Helper: OpenCV capture initialisation
# ---------------------------------------------------------------------------

def _open_capture(cam_id: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """
    Open and configure a ``cv2.VideoCapture`` device.

    Parameters
    ----------
    cam_id : int
        Camera index (0 = default system camera).
    width, height : int
        Requested resolution.  The OS may not honour exact values.
    fps : int
        Requested frame rate.

    Returns
    -------
    cv2.VideoCapture
        Opened and configured capture object.

    Raises
    ------
    RuntimeError
        If the camera cannot be opened.
    """
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera #{cam_id}.  "
            "Check that your webcam is connected and not in use by another app."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS,          fps)

    actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info(
        "Camera opened — requested %dx%d@%dfps, got %dx%d@%.1ffps",
        width, height, fps, actual_w, actual_h, actual_fps,
    )
    return cap


# ---------------------------------------------------------------------------
# Helper: HUD draw functions
# ---------------------------------------------------------------------------

def _draw_ibb(frame: np.ndarray) -> None:
    """
    Draw the Interaction Bounding Box centred on the frame.

    The IBB is a rectangle defining the optimal active zone for gesture input.
    Corner accent marks use an Iron Man HUD aesthetic.
    """
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    x1 = cx - IBB_WIDTH  // 2
    y1 = cy - IBB_HEIGHT // 2
    x2 = cx + IBB_WIDTH  // 2
    y2 = cy + IBB_HEIGHT // 2

    # Outer glow border
    cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2),
                  (20, 100, 120), 1, HUD_LINE)
    # Primary IBB rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), IBB_COLOR, 2, HUD_LINE)

    # Corner accent marks (HUD style)
    corner_len       = 20
    corner_thickness = 3
    corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    for cx_, cy_ in corners:
        dx = corner_len if cx_ == x1 else -corner_len
        dy = corner_len if cy_ == y1 else -corner_len
        cv2.line(frame, (cx_, cy_), (cx_ + dx, cy_),
                 HUD_COLOR_ACCENT, corner_thickness, HUD_LINE)
        cv2.line(frame, (cx_, cy_), (cx_, cy_ + dy),
                 HUD_COLOR_ACCENT, corner_thickness, HUD_LINE)


def _draw_state_badge(
    frame: np.ndarray,
    state: GestureState,
    fps: float,
) -> None:
    """
    Draw the current system state as a colour-coded badge in the top-left
    corner, plus an FPS counter in the bottom-right corner.

    State colours (v3)
    ------------------
      IDLE          → Grey text, minimal
      FIST_ACTIVE   → Amber/gold text with a dark background panel + glow border

    Parameters
    ----------
    frame : np.ndarray
        The annotated frame to draw on (modified in-place).
    state : GestureState
        Current gesture state from the detector.
    fps : float
        Measured frames per second of the main loop.
    """
    h, w = frame.shape[:2]

    # --- State badge ---
    if state == GestureState.FIST_ACTIVE:
        label       = "FIST — ORBITING"
        color       = HUD_COLOR_FIST
        panel_alpha = 0.45
        panel_rect  = (8, 8, 270, 44)
    else:
        label       = "IDLE"
        color       = HUD_COLOR_IDLE
        panel_alpha = 0.0
        panel_rect  = None

    # Semi-transparent background panel when FIST_ACTIVE
    if panel_rect:
        x1, y1, x2, y2 = panel_rect
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), HUD_COLOR_OVERLAY, -1)
        cv2.addWeighted(overlay, panel_alpha, frame, 1 - panel_alpha, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, HUD_LINE)

    cv2.putText(
        frame, label, (16, 36),
        HUD_FONT, HUD_FONT_SCALE, color, HUD_THICKNESS, HUD_LINE,
    )

    # Status indicator dot (top-right corner)
    dot_color = HUD_COLOR_FIST if state == GestureState.FIST_ACTIVE else (80, 80, 80)
    cv2.circle(frame, (w - 30, 22), 8, dot_color, -1, HUD_LINE)

    # --- FPS counter ---
    fps_text = f"FPS: {fps:.1f}"
    (tw, th), _ = cv2.getTextSize(fps_text, HUD_FONT, 0.55, 1)
    cv2.putText(
        frame, fps_text, (w - tw - 12, h - 12),
        HUD_FONT, 0.55, HUD_COLOR_FPS, 1, HUD_LINE,
    )

    # --- Quit hint ---
    cv2.putText(
        frame, "Press 'Q' to quit", (12, h - 12),
        HUD_FONT, 0.50, HUD_COLOR_QUIT, 1, HUD_LINE,
    )


def _draw_orientation_vector(
    frame: np.ndarray,
    result,
) -> None:
    """
    When FIST_ACTIVE, visualise the hand orientation vector as a HUD arrow.

    The arrow represents V = mid(Index_MCP, Pinky_MCP) − Wrist, drawn from
    the frame centre and scaled for visibility.  The anchor vector is
    separately drawn as a reference line to show angular deviation visually.

    Parameters
    ----------
    frame : np.ndarray
        Frame to annotate in-place.
    result : GestureResult
        Current gesture result.
    """
    if result.state != GestureState.FIST_ACTIVE:
        return
    if result.orientation_vector is None:
        return

    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    scale = 130.0
    vx = result.orientation_vector[0]
    vy = result.orientation_vector[1]

    end_x = int(cx + vx * scale)
    end_y = int(cy + vy * scale)

    # Current orientation arrow (gold)
    cv2.arrowedLine(
        frame,
        (cx, cy),
        (end_x, end_y),
        HUD_COLOR_FIST,
        2,
        HUD_LINE,
        tipLength=0.3,
    )

    # Anchor vector reference line (dim grey) — shows the Point Zéro
    if result.anchor_vector is not None:
        ax = result.anchor_vector[0]
        ay = result.anchor_vector[1]
        anc_x = int(cx + ax * scale)
        anc_y = int(cy + ay * scale)
        cv2.line(frame, (cx, cy), (anc_x, anc_y), (80, 80, 80), 1, HUD_LINE)

    # Vector readout label
    cv2.putText(
        frame,
        f"V({vx:+.3f}, {vy:+.3f})",
        (cx + 8, cy - 8),
        HUD_FONT,
        0.45,
        HUD_COLOR_FIST,
        1,
        HUD_LINE,
    )


# ---------------------------------------------------------------------------
# Main execution loop
# ---------------------------------------------------------------------------

def run() -> None:
    """
    Application entry point — initialise all subsystems and run the
    main frame-processing loop.

    Loop body (per frame)
    ----------------------
    1.  Read frame from camera.
    2.  Pass frame through HandTracker (flip + annotate + get LandmarkData).
    3.  Pass LandmarkData through GestureDetector → GestureResult.
    4.  Route GestureResult events to CameraController:
          just_activated  → on_fist_start()  (fires keyDown + mouseDown ONCE)
          FIST_ACTIVE     → on_fist_move()   (fires moveRel + scroll only)
          just_released   → on_fist_end()    (fires keyUp  + mouseUp  ONCE)
    5.  Draw HUD overlays (IBB, state badge, FPS, orientation vector).
    6.  Display the annotated frame in an OpenCV window.
    7.  Poll for 'Q' keypress to exit.

    Resource cleanup
    ----------------
    A ``try/finally`` block guarantees:
    • Camera is released.
    • OpenCV windows are destroyed.
    • Any held keys / mouse buttons are force-released via
      ``controller.emergency_release()``.
    """
    logger.info("=== StarkHand-Lab v3 starting (Closed Fist | Kp=%.1f) ===", KP_GAIN)

    # Initialise subsystems
    cap        = _open_capture(CAMERA_ID, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
    tracker    = HandTracker()
    detector   = GestureDetector()
    controller = CameraController()

    # FPS measurement state
    prev_time: float  = time.perf_counter()
    fps: float        = 0.0

    # Monotonically-increasing timestamp for MediaPipe Tasks API VIDEO mode.
    start_time: float = time.perf_counter()

    logger.info("Entering main loop — press 'Q' inside the OpenCV window to quit.")

    try:
        while True:
            # ----------------------------------------------------------
            # 1. Frame acquisition
            # ----------------------------------------------------------
            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                logger.error("Failed to read frame from camera — exiting.")
                break

            # ----------------------------------------------------------
            # 2. Timestamp for MediaPipe (strictly monotonic, in ms)
            # ----------------------------------------------------------
            timestamp_ms = int((time.perf_counter() - start_time) * 1000)

            # ----------------------------------------------------------
            # 3. Hand tracking + annotation (single inference pass)
            # ----------------------------------------------------------
            display_frame, landmark_data = tracker.process_and_draw(
                raw_frame, timestamp_ms
            )

            # ----------------------------------------------------------
            # 4. Gesture detection
            # ----------------------------------------------------------
            gesture_result = detector.update(landmark_data)

            # ----------------------------------------------------------
            # 5. Route gesture events → camera controller
            #
            # Anti-Freeze OS Gate routing:
            #   just_activated → on_fist_start() : keyDown + mouseDown ONCE
            #   FIST_ACTIVE    → on_fist_move()  : moveRel + scroll only
            #   just_released  → on_fist_end()   : keyUp  + mouseUp  ONCE
            # ----------------------------------------------------------
            if gesture_result.just_activated:
                controller.on_fist_start()

            elif (
                gesture_result.state == GestureState.FIST_ACTIVE
                and not gesture_result.just_activated
            ):
                controller.on_fist_move(
                    gesture_result.delta_x,
                    gesture_result.delta_y,
                    gesture_result.delta_scale,
                )

            if gesture_result.just_released:
                controller.on_fist_end()

            # ----------------------------------------------------------
            # 6. HUD overlays
            # ----------------------------------------------------------
            _draw_ibb(display_frame)
            _draw_orientation_vector(display_frame, gesture_result)
            _draw_state_badge(display_frame, gesture_result.state, fps)

            # ----------------------------------------------------------
            # 7. Display
            # ----------------------------------------------------------
            cv2.imshow("StarkHand-Lab v3 | Fusion 360 Gesture Control", display_frame)

            # ----------------------------------------------------------
            # 8. FPS calculation (instantaneous, updated every frame)
            # ----------------------------------------------------------
            now       = time.perf_counter()
            delta_t   = now - prev_time
            fps       = 1.0 / delta_t if delta_t > 0 else fps
            prev_time = now

            # ----------------------------------------------------------
            # 9. Key event — 'Q' exits the loop
            #    waitKey(1) yields control to the OS for ≥1 ms,
            #    allowing the window to process events and repaint.
            # ----------------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                logger.info("'Q' pressed — shutting down.")
                break

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received — shutting down.")

    finally:
        # -----------------------------------------------------------------
        # Resource cleanup — always executed regardless of how the loop ends
        # -----------------------------------------------------------------
        logger.info("Releasing resources...")

        # Force-release any held pyautogui inputs (safety guarantee)
        controller.emergency_release()

        # Release camera
        cap.release()

        # Close HandTracker (frees MediaPipe graph)
        tracker.close()

        # Destroy all OpenCV windows.
        # waitKey(1) after destroyAllWindows forces Win32 message loop flush
        # to prevent ghost windows on Windows.
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        logger.info("=== StarkHand-Lab stopped cleanly ===")


# ---------------------------------------------------------------------------
# Entry point guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run()
