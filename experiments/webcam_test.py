"""
starkhand-lab — Webcam Diagnostic / Smoke Test
================================================
A standalone, dependency-minimal script for verifying that the system
camera works correctly *before* running the full starkhand-lab pipeline.

This script intentionally does NOT import any project modules so it can
be used to isolate camera problems from MediaPipe or gesture-detection
problems.

Usage
-----
    python experiments/webcam_test.py

What it tests
--------------
1. Camera opens successfully at the configured resolution.
2. Frames are read without error.
3. FPS counter shows real-time performance.
4. Horizontal flip is applied (mirror UX — confirms cv2.flip works).
5. Basic overlay rendering (resolution, FPS, timestamp) is functional.

Press 'Q' inside the OpenCV window to close the test.
Press 'F' to toggle the horizontal flip on/off for debugging.
Press 'S' to save a single frame snapshot to the experiments/ directory.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Inline config — deliberately not importing from utils.config so this
# script is truly standalone (no src/ path manipulation required).
# ---------------------------------------------------------------------------
CAMERA_ID     = 0
CAMERA_WIDTH  = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS    = 30

WINDOW_TITLE  = "StarkHand-Lab — Webcam Diagnostic"
SAVE_DIR      = Path(__file__).resolve().parent  # experiments/

# HUD colours (BGR)
COLOR_GREEN  = (0,   230,  80)
COLOR_CYAN   = (0,   220, 255)
COLOR_WHITE  = (240, 240, 240)
COLOR_YELLOW = (0,   220, 180)
COLOR_RED    = (50,   50, 220)
COLOR_DARK   = (20,   20,  30)

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.60
THICKNESS  = 2
LINE_AA    = cv2.LINE_AA


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def open_camera() -> cv2.VideoCapture:
    """
    Open and configure the webcam for the smoke test.

    Returns
    -------
    cv2.VideoCapture

    Raises
    ------
    SystemExit
        If the camera cannot be opened (avoids cryptic crash further down).
    """
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print(
            f"[ERROR] Cannot open camera #{CAMERA_ID}.\n"
            "  → Check that your webcam is plugged in and not in use by another application.\n"
            "  → Try changing CAMERA_ID (0, 1, 2…) in this script."
        )
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)

    actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"[OK]  Camera #{CAMERA_ID} opened.\n"
        f"      Requested:  {CAMERA_WIDTH}×{CAMERA_HEIGHT} @ {CAMERA_FPS} fps\n"
        f"      Actual:     {actual_w}×{actual_h} @ {actual_fps:.1f} fps"
    )
    return cap


# ---------------------------------------------------------------------------
# HUD rendering
# ---------------------------------------------------------------------------

def draw_hud(
    frame: np.ndarray,
    fps: float,
    flip_active: bool,
    frame_count: int,
) -> None:
    """
    Draw diagnostic information onto the frame.

    Overlay elements:
    - Top-left panel: resolution, FPS, flip state, frame count, timestamp
    - Centre crosshair: visual reference for frame centre
    - Border: coloured frame border (green = flip on, red = flip off)

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to annotate in-place.
    fps : float
        Current frames per second.
    flip_active : bool
        Whether horizontal flip is currently applied.
    frame_count : int
        Running count of processed frames since startup.
    """
    h, w = frame.shape[:2]

    # --- Coloured border (indicates flip state) ---
    border_color = COLOR_GREEN if flip_active else COLOR_RED
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 4)

    # --- Semi-transparent info panel ---
    panel_w, panel_h = 340, 155
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), COLOR_DARK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), COLOR_CYAN, 1, LINE_AA)

    # Panel title
    cv2.putText(frame, "STARKHAND-LAB  WEBCAM TEST",
                (18, 34), FONT, 0.50, COLOR_CYAN, 1, LINE_AA)

    # Info lines
    lines = [
        (f"Resolution : {w} x {h}",      COLOR_WHITE),
        (f"FPS        : {fps:6.1f}",      COLOR_GREEN),
        (f"Frames     : {frame_count}",   COLOR_WHITE),
        (f"Mirror Flip: {'ON' if flip_active else 'OFF'}",
         COLOR_GREEN if flip_active else COLOR_RED),
        (f"Time       : {datetime.now().strftime('%H:%M:%S')}",  COLOR_YELLOW),
    ]
    for i, (text, color) in enumerate(lines):
        y = 58 + i * 22
        cv2.putText(frame, text, (18, y), FONT, 0.52, color, 1, LINE_AA)

    # --- Crosshair at frame centre ---
    cx, cy = w // 2, h // 2
    ch_len, ch_gap = 30, 8
    cv2.line(frame, (cx - ch_len, cy), (cx - ch_gap, cy), COLOR_CYAN, 1, LINE_AA)
    cv2.line(frame, (cx + ch_gap, cy), (cx + ch_len, cy), COLOR_CYAN, 1, LINE_AA)
    cv2.line(frame, (cx, cy - ch_len), (cx, cy - ch_gap), COLOR_CYAN, 1, LINE_AA)
    cv2.line(frame, (cx, cy + ch_gap), (cx, cy + ch_len), COLOR_CYAN, 1, LINE_AA)
    cv2.circle(frame, (cx, cy), 3, COLOR_CYAN, -1, LINE_AA)

    # --- Key hints at bottom ---
    hints = "'Q' quit  |  'F' toggle flip  |  'S' save snapshot"
    cv2.putText(frame, hints, (10, h - 12), FONT, 0.45, (80, 80, 80), 1, LINE_AA)


# ---------------------------------------------------------------------------
# Snapshot helper
# ---------------------------------------------------------------------------

def save_snapshot(frame: np.ndarray) -> None:
    """
    Write the current frame as a PNG file in the experiments/ directory.

    Parameters
    ----------
    frame : np.ndarray
        Frame to save.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = SAVE_DIR / f"snapshot_{timestamp}.png"
    cv2.imwrite(str(path), frame)
    print(f"[SNAPSHOT] Saved → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    """Main diagnostic loop."""
    print("=" * 55)
    print("  StarkHand-Lab — Webcam Diagnostic Tool")
    print("=" * 55)

    cap         = open_camera()
    flip_active = True
    frame_count = 0
    prev_time   = time.perf_counter()
    fps         = 0.0

    print("\nRunning… Press 'Q' in the video window to quit.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Frame read failed — check camera connection.")
                break

            frame_count += 1

            # Apply optional horizontal flip (mirrors the image)
            if flip_active:
                frame = cv2.flip(frame, 1)

            # FPS calculation
            now     = time.perf_counter()
            delta   = now - prev_time
            fps     = 1.0 / delta if delta > 0 else fps
            prev_time = now

            # Draw HUD
            draw_hud(frame, fps, flip_active, frame_count)

            # Display
            cv2.imshow(WINDOW_TITLE, frame)

            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                print("[INFO] Quit requested.")
                break
            elif key in (ord("f"), ord("F")):
                flip_active = not flip_active
                state = "ON" if flip_active else "OFF"
                print(f"[INFO] Flip toggled → {state}")
            elif key in (ord("s"), ord("S")):
                save_snapshot(frame)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print(f"\n[DONE] Processed {frame_count} frames.  Camera released.")


if __name__ == "__main__":
    run()
