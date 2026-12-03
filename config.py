"""Central configuration: paths, MediaPipe landmark indices and default thresholds.

Every threshold lives in `Settings` so the Streamlit sidebar can override it
without touching the detection code.
"""
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
LOGS_DIR = BASE_DIR / "logs"
ALARM_PATH = ASSETS_DIR / "alarm.wav"
MODEL_PATH = ASSETS_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
APP_TITLE = "Sleep Detection AI Agent"

# --- MediaPipe face landmark indices (same indices for Face Mesh / FaceLandmarker) ---
# Eye order: [outer corner, upper-1, upper-2, inner corner, lower-2, lower-1]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
# Mouth order: [left corner, right corner, top1, bottom1, top2, bottom2, top3, bottom3]
MOUTH = [78, 308, 81, 178, 13, 14, 311, 402]
MOUTH_LOOP = [78, 81, 13, 311, 308, 402, 14, 178]  # inner-lip outline for drawing


@dataclass
class Settings:
    # Camera
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480

    # Eyes
    ear_threshold: float = 0.21        # fallback if calibration is off/fails
    auto_calibrate: bool = True        # measure the user's open-eye EAR at start
    calibration_seconds: float = 4.0
    calibration_ratio: float = 0.70    # threshold = ratio * median open-eye EAR
    ear_threshold_min: float = 0.15
    ear_threshold_max: float = 0.28
    reopen_grace_sec: float = 0.20     # tiny "eyes open" flickers do not reset the timer
    drowsy_closure_sec: float = 1.5    # normal blinks are ~0.1-0.4 s
    sleep_closure_sec: float = 3.0

    # Yawning
    mar_threshold: float = 0.60
    yawn_min_sec: float = 1.5
    yawn_grace_sec: float = 0.30
    repeated_yawn_count: int = 3
    repeated_yawn_window_sec: float = 600.0

    # Alerts
    repeated_drowsy_count: int = 3
    repeated_drowsy_window_sec: float = 300.0
    alert_cooldown_sec: float = 10.0
    alert_display_sec: float = 5.0
    sound_enabled: bool = True

    # Logging
    log_interval_sec: float = 0.5
