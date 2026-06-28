"""
starkhand-lab — Configuration Module (v3 — Closed Fist / Poing Fermé)
=======================================================================
Central configuration store for all tunable parameters in the system.
Modifying values here propagates changes across every module without
touching business logic code.

Architecture note: all values are plain module-level constants so they
can be imported directly (``from utils.config import CAMERA_WIDTH``) or
used via the CONFIG dict for serialisation / UI display.

v3 Changes
----------
• Replaced Claw/GRAB threshold parameters with Closed Fist (Poing Fermé)
  detection thresholds: FIST_FINGER_CURL_THRESHOLD, FIST_THUMB_FOLD_THRESHOLD.
• Added KP_GAIN = 1.8 for the quadratic Proportional Rotation Law.
• Replaced depth-based zoom parameters with fist-scale zoom parameters:
  FIST_SCALE_DEAD_ZONE, FIST_SCALE_SCROLL_ACCUMULATE.
• Removed legacy GRAB_THUMB_INDEX_MIN_DIST / GRAB_THUMB_INDEX_MAX_DIST.
• Removed legacy FINGER_CURL_THRESHOLD (superseded by FIST_FINGER_CURL_THRESHOLD).
"""

# ---------------------------------------------------------------------------
# Camera / capture settings
# ---------------------------------------------------------------------------

CAMERA_ID: int = 0
"""Index of the webcam device.  0 = default system camera."""

CAMERA_WIDTH: int = 1280
"""Desired horizontal capture resolution in pixels."""

CAMERA_HEIGHT: int = 720
"""Desired vertical capture resolution in pixels."""

CAMERA_FPS: int = 30
"""Target frames-per-second for the capture device."""


# ---------------------------------------------------------------------------
# MediaPipe Hands — model quality thresholds
# ---------------------------------------------------------------------------

MIN_DETECTION_CONFIDENCE: float = 0.7
"""
Minimum confidence score [0.0, 1.0] for the palm-detection model to
consider a hand present in a frame.  Lower = more permissive (more false
positives); higher = stricter (more misses in cluttered backgrounds).
"""

MIN_TRACKING_CONFIDENCE: float = 0.5
"""
Minimum confidence score for the landmark-tracking model once a hand has
been detected.  Tracking is cheaper than detection; this threshold can
afford to be slightly lower.
"""

MAX_NUM_HANDS: int = 1
"""
Number of hands to track simultaneously.  Restricting to 1 keeps the
gesture state machine deterministic and reduces GPU/CPU load.
"""


# ---------------------------------------------------------------------------
# Interaction bounding box (IBB)
# ---------------------------------------------------------------------------

IBB_WIDTH: int = 700
"""Horizontal extent of the Interaction Bounding Box in pixels."""

IBB_HEIGHT: int = 500
"""Vertical extent of the Interaction Bounding Box in pixels."""

IBB_COLOR: tuple = (0, 220, 255)
"""BGR colour used to draw the IBB rectangle on the HUD overlay."""


# ---------------------------------------------------------------------------
# EMA Smoothing — general purpose (position, non-rotation signals)
# ---------------------------------------------------------------------------

SMOOTHING_ALPHA: float = 0.2
"""
General-purpose EMA blending factor α ∈ (0, 1].
  • α = 1.0  → no smoothing (raw signal)
  • α → 0    → very heavy smoothing (slow, lag-heavy response)
  • α = 0.2  → ~4-5 frame lag, good balance for 30 fps webcam input.
"""


# ---------------------------------------------------------------------------
# Adaptive High-Smoothing — rotation / angular signals
# ---------------------------------------------------------------------------

ROTATION_SMOOTHING_ALPHA: float = 0.1
"""
Tightened EMA blending factor for rotation deltas (Pitch / Yaw).
α = 0.1 at 30 fps → time constant τ ≈ 9-10 frames ≈ 300 ms.
"""

DEAD_ZONE_DEGREES: float = 2.0
"""
Angular dead-zone threshold in degrees.
Signals below this are clamped to zero to eliminate micro-tremor drift.
"""

NORM_TO_DEGREES_SCALE: float = 90.0
"""
Approximate conversion factor: 1.0 normalised unit ≈ 90° of physical rotation.
A typical webcam spans ~90° horizontal FOV across the normalised [0,1] range.
"""


# ---------------------------------------------------------------------------
# Closed Fist (Poing Fermé) detection thresholds  [v3 — replaces GRAB params]
# ---------------------------------------------------------------------------

FIST_FINGER_CURL_THRESHOLD: float = 0.13
"""
Maximum normalised Euclidean distance between a finger's TIP and its MCP
(metacarpophalangeal base knuckle) for the finger to be classified as
'fully curled into the palm'.

Applied independently to all four fingers:
  Index  : dist(L8,  L5)
  Middle : dist(L12, L9)
  Ring   : dist(L16, L13)
  Pinky  : dist(L20, L17)

A tighter value demands a tighter fist; 0.13 is calibrated for a firm,
natural closed fist at typical webcam distances (40–70 cm).

Units: MediaPipe normalised coordinate space (0.0 – 1.0 per axis).
"""

FIST_THUMB_FOLD_THRESHOLD: float = 0.14
"""
Maximum normalised Euclidean distance between Thumb Tip (L4) and Index MCP
(L5) for the thumb to be classified as 'folded over / resting on the fist'.

Guards against false positives where all fingers curl but the thumb is
still extended (e.g., a thumbs-up shape).

Units: MediaPipe normalised coordinate space.
"""


# ---------------------------------------------------------------------------
# Proportional Rotation Law — Kp gain  [v3 — new]
# ---------------------------------------------------------------------------

KP_GAIN: float = 5.0
"""
Proportional gain constant for the quadratic rotation control law.

Control law (per axis):
    speed = KP_GAIN × Error × |Error|

Where Error is the angular deviation (normalised units) of the current fist
orientation from the frozen anchor.

Quadratic behaviour:
  • Small errors  → speed scales as Error² → fine, tremor-resistant control.
  • Large errors  → speed grows quickly    → fast, decisive camera orbiting.
  • Error = 0     → speed = 0 exactly      → perfect zero-drift stop.

Tuning guide:
  KP_GAIN = 1.8  → too small for Fusion 360 (pixel output below drag threshold).
  KP_GAIN = 5.0  → calibrated to produce 10-30 px/frame at a moderate tilt,
                   clearing Fusion 360's internal minimum drag distance.
  KP_GAIN = 8.0+ → aggressive; camera sweeps very fast on small tilts.
"""

FUSION_MULTIPLIER: float = 3.5
"""
Fusion 360-specific output multiplier applied AFTER all smoothing, on top
of OS_GAIN, immediately before pyautogui.moveRel().

Fusion 360 uses a minimum drag distance filter before entering Free Orbit:
small pixel deltas (< ~5 px) are silently discarded as click noise.  This
multiplier ensures even small intentional tilts produce enough pixel movement
to cross that filter, without changing the control law shape.

Decoupled from KP_GAIN so they can be tuned independently:
  FUSION_MULTIPLIER = 1.0  → disable (rely on KP_GAIN and OS_GAIN alone).
  FUSION_MULTIPLIER = 3.5  → recommended for Fusion 360 at 1080p / 1440p.
  FUSION_MULTIPLIER = 5.0+ → for 4K displays with fractional DPI scaling.
"""

ORIENTATION_SENSITIVITY: float = 3.5
"""
Final pixel-space multiplier applied to the quadratic speed output before
calling pyautogui.moveRel().  A user-facing sensitivity knob layered on
top of KP_GAIN.
"""


# ---------------------------------------------------------------------------
# Fist-Scale Depth Zooming  [v3 — replaces Z-depth parameters]
# ---------------------------------------------------------------------------

FIST_SCALE_DEAD_ZONE: float = 0.010
"""
Minimum absolute change in normalised fist scale from the activation anchor
before zoom events are triggered.

Fist scale is defined as dist(Wrist[0], Middle_MCP[9]).

Below this threshold the fist is considered stationary in depth, filtering
natural sway noise and minor grip variations.

Units: MediaPipe normalised coordinate units.
Empirical noise floor ≈ 0.005–0.008 units; 0.010 provides safe headroom.
"""

FIST_SCALE_SCROLL_ACCUMULATE: float = 0.020
"""
Amount of fist-scale deviation (normalised units) that must accumulate
before a single mouse scroll tick is emitted.

Lower values → more scroll ticks per unit of hand motion (faster zoom).
Higher values → fewer ticks (slower, coarser zoom).
"""


# ---------------------------------------------------------------------------
# Open Hand (Main Ouverte) thresholds  [Debug Cube Mode]
# ---------------------------------------------------------------------------

OPEN_HAND_MIN_FINGER_EXTENSION: float = 0.20
"""
Minimum normalised Euclidean distance between a finger's TIP and its MCP
for the finger to be classified as 'extended' (open hand).
Used primarily in the 3D Cube debug mode to activate tracking.
"""

CUBE_ROTATION_SMOOTHING_ALPHA: float = 0.15
"""
EMA smoothing alpha specifically tuned for the 3D debug cube rotation.
Allows for responsive but smooth wireframe rotation.
"""

PINCH_START_THRESHOLD: float = 0.04
"""
Normalised distance between Thumb TIP and Index TIP to trigger a Grab state.
"""

PINCH_RELEASE_THRESHOLD: float = 0.09
"""
Normalised distance between Thumb TIP and Index TIP to release a Grab state.
Used with PINCH_START_THRESHOLD to create hysteresis and avoid flickering.
"""

PINCH_RELEASE_FRAMES_TOLERANCE: int = 10
"""
Number of consecutive frames the pinch distance must exceed PINCH_RELEASE_THRESHOLD
before the grab is actually released (Sticky Grab).
"""

CUBE_SENSITIVITY: float = 180.0
"""
Multiplier to convert hand position deltas into rotation degrees.
"""

CUBE_ROLL_DEAD_ZONE: float = 2.0
"""
Minimum delta in degrees required to register a roll rotation (prevents jitter).
"""

CUBE_ROLL_SMOOTHING_ALPHA: float = 0.15
"""
EMA smoothing alpha specifically tuned for wrist roll rotation.
"""


# ---------------------------------------------------------------------------
# Virtual Trackball strategy parameters  [Stark Interaction Engine]
# ---------------------------------------------------------------------------

TRACKBALL_SPHERE_RADIUS: float = 0.4
"""
Radius of the virtual sphere in normalised frame units.
The sphere is centred at (0.5, 0.5) in image space.
Larger radius = less sensitive (more hand movement per degree).
Smaller radius = more sensitive (small movements → large rotations).
Recommended range: [0.25, 0.6].
"""

TRACKBALL_SENSITIVITY: float = 150.0
"""
Scaling factor from trackball arc angle (radians) to degrees of rotation.
Higher = faster rotation response per unit of hand motion.
Recommended range: [80, 300].
"""


# ---------------------------------------------------------------------------
# Arcball strategy parameters  [Stark Interaction Engine — planned]
# ---------------------------------------------------------------------------

ARCBALL_SPHERE_RADIUS: float = 0.4
"""
Radius of the arcball sphere in normalised frame units.
Used by the planned quaternion-based ArcballStrategy.
Same default as TRACKBALL_SPHERE_RADIUS for direct comparison.
"""


# ---------------------------------------------------------------------------
# Position Mapping → Fusion 360 mode  [main_fusion_position.py]
# ---------------------------------------------------------------------------

FUSION_POS_DEAD_ZONE: float = 0.12
"""
Radius of the dead zone around the screen centre (normalised units).
Hand offsets below this threshold produce no mouse movement, allowing
the user to hold their hand near the centre without drifting.
Range [0, 0.5].  0.0 = no dead zone.  0.12 = ~10% of half-frame width.
"""

FUSION_POS_SENSITIVITY: float = 18.0
"""
Pixels per frame sent via pyautogui.moveRel() at maximum hand offset.
The full hand offset (0.5 normalised units after dead zone subtraction)
maps to this pixel value.
Higher = faster camera rotation per unit of hand movement.
Recommended range: [8, 40].  18 is calibrated for 1080p at 30 fps.
"""

FUSION_POS_OS_GAIN: float = 2.5
"""
Win32 pixel delta multiplier applied immediately before moveRel().
Compensates for the Windows mouse-threshold filter (SPI_GETMOUSETHRESHOLD)
and Fusion 360's minimum internal drag distance.
Identical role to OS_GAIN in camera_controller.py.
"""

FUSION_POS_MODIFIER_SETTLE_MS: float = 0.02
"""
Delay (seconds) between keyDown('shift') and mouseDown('middle').
Allows the Win32 GetAsyncKeyState table to propagate VK_SHIFT before
the Middle Mouse Button event arrives at Fusion 360's message pump.
Identical role to _MODIFIER_SETTLE_DELAY_S in camera_controller.py.
"""

FUSION_POS_DRAG_KICKSTART_PX: int = 5
"""
Pixel nudge sent immediately after mouseDown('middle') to cross Fusion 360's
minimum-drag-distance filter.  Without this, the first few moveRel() calls
are silently discarded as click noise rather than orbit events.
"""


# ---------------------------------------------------------------------------
# Fusion V2 — FistDetector hysteresis & confidence  [main_fusion_v2.py]
# ---------------------------------------------------------------------------

FIST_ENTER_CONFIDENCE: float = 0.65
"""
Minimum fist-confidence score [0.0, 1.0] required to START the activation
counter toward FIST state.  Higher = stricter entry, fewer false positives.
Asymmetric with FIST_EXIT_CONFIDENCE to create a hysteresis gap.
"""

FIST_EXIT_CONFIDENCE: float = 0.40
"""
Fist-confidence score below which the release counter is incremented.
Must be strictly lower than FIST_ENTER_CONFIDENCE to guarantee hysteresis.
The gap (0.65 − 0.40 = 0.25) prevents flickering at the boundary.
"""

FIST_CONFIRM_FRAMES: int = 3
"""
Number of consecutive frames the fist confidence must exceed
FIST_ENTER_CONFIDENCE before the state transitions to FIST.
At 20 fps → 3 frames ≈ 150 ms activation latency (acceptable, natural feel).
"""

FIST_RELEASE_FRAMES: int = 5
"""
Number of consecutive frames the fist confidence must stay below
FIST_EXIT_CONFIDENCE before the state transitions back to OPEN/LOST.
Longer than FIST_CONFIRM_FRAMES to create a "sticky" release behaviour:
the user must clearly open their hand before control stops.
At 20 fps → 5 frames ≈ 250 ms release latency.
"""


# ---------------------------------------------------------------------------
# Fusion V2 — Adaptive Position Filter  [main_fusion_v2.py]
# ---------------------------------------------------------------------------

FUSION_POS_ALPHA_SLOW: float = 0.12
"""
EMA blending factor α when the hand is moving slowly (speed < SPEED_SLOW).
Heavy smoothing: eliminates jitter and tremor when the hand is nearly still.
Recommended range: [0.08, 0.20].
"""

FUSION_POS_ALPHA_FAST: float = 0.35
"""
EMA blending factor α when the hand is moving quickly (speed > SPEED_FAST).
More responsive: reduces lag for intentional, deliberate movements.
Recommended range: [0.25, 0.50].
"""

FUSION_POS_SPEED_SLOW: float = 0.03
"""
Normalised hand speed (units/frame) below which ALPHA_SLOW is applied.
Measured as hypot(Δx, Δy) between consecutive frames in [0, 1] space.
"""

FUSION_POS_SPEED_FAST: float = 0.12
"""
Normalised hand speed (units/frame) above which ALPHA_FAST is applied.
Between SPEED_SLOW and SPEED_FAST, alpha is linearly interpolated.
"""


# ---------------------------------------------------------------------------
# Fusion V2 — Performance Mode  [main_fusion_v2.py]
# ---------------------------------------------------------------------------

FUSION_PERF_WIDTH: int = 640
"""
Camera capture width in Performance Mode.
Lower resolution reduces MediaPipe inference time significantly (~40% speedup
vs 1280×720) with minimal impact on landmark quality for gesture detection.
"""

FUSION_PERF_HEIGHT: int = 480
"""
Camera capture height in Performance Mode.
"""

FUSION_PERF_TARGET_FPS: int = 20
"""
Target frame rate cap in Performance Mode.
The main loop inserts an adaptive sleep at the end of each iteration to
approach this rate without busy-waiting.
20 fps provides smooth gesture response while halving CPU load vs 30 fps.
"""

FUSION_PERF_HUD_SKIP: int = 2
"""
Redraw the HUD overlay only once every N frames in Performance Mode.
HUD rendering (text, rectangles, blending) is surprisingly expensive;
skipping frames is invisible at 20+ fps.
N=1 = every frame (disabled), N=2 = every other frame (recommended).
"""


# ---------------------------------------------------------------------------
# Serialisable summary dict (useful for logging / UI display)
# ---------------------------------------------------------------------------

CONFIG: dict = {
    # Camera
    "camera_id":                      CAMERA_ID,
    "camera_width":                   CAMERA_WIDTH,
    "camera_height":                  CAMERA_HEIGHT,
    "camera_fps":                     CAMERA_FPS,
    # MediaPipe
    "min_detection_confidence":       MIN_DETECTION_CONFIDENCE,
    "min_tracking_confidence":        MIN_TRACKING_CONFIDENCE,
    "max_num_hands":                  MAX_NUM_HANDS,
    # IBB
    "ibb_width":                      IBB_WIDTH,
    "ibb_height":                     IBB_HEIGHT,
    # Smoothing
    "smoothing_alpha":                SMOOTHING_ALPHA,
    "rotation_smoothing_alpha":       ROTATION_SMOOTHING_ALPHA,
    "dead_zone_degrees":              DEAD_ZONE_DEGREES,
    "norm_to_degrees_scale":          NORM_TO_DEGREES_SCALE,
    # Fist detection
    "fist_finger_curl_threshold":     FIST_FINGER_CURL_THRESHOLD,
    "fist_thumb_fold_threshold":      FIST_THUMB_FOLD_THRESHOLD,
    # Control law
    "kp_gain":                        KP_GAIN,
    "fusion_multiplier":              FUSION_MULTIPLIER,
    "orientation_sensitivity":        ORIENTATION_SENSITIVITY,
    # Zoom
    "fist_scale_dead_zone":           FIST_SCALE_DEAD_ZONE,
    "fist_scale_scroll_accumulate":   FIST_SCALE_SCROLL_ACCUMULATE,
    # Debug Cube
    "open_hand_min_finger_ext":       OPEN_HAND_MIN_FINGER_EXTENSION,
    "cube_rotation_smoothing_alpha":  CUBE_ROTATION_SMOOTHING_ALPHA,
    "pinch_start_threshold":          PINCH_START_THRESHOLD,
    "pinch_release_threshold":        PINCH_RELEASE_THRESHOLD,
    "pinch_release_frames_tolerance": PINCH_RELEASE_FRAMES_TOLERANCE,
    "cube_sensitivity":               CUBE_SENSITIVITY,
    "cube_roll_dead_zone":            CUBE_ROLL_DEAD_ZONE,
    "cube_roll_smoothing_alpha":      CUBE_ROLL_SMOOTHING_ALPHA,
    # Virtual Trackball
    "trackball_sphere_radius":        TRACKBALL_SPHERE_RADIUS,
    "trackball_sensitivity":          TRACKBALL_SENSITIVITY,
    # Arcball
    "arcball_sphere_radius":          ARCBALL_SPHERE_RADIUS,
}
