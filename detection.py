"""Face landmark extraction (MediaPipe FaceLandmarker) and the per-frame pipeline.

FaceAnalyzer      : frame -> landmarks, EAR, MAR           (the only MediaPipe-dependent class)
DrowsinessMonitor : frame -> EyeStatus + YawnStatus + alert (glues all modules together)
"""
from __future__ import annotations

import shutil
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from alert_system import Alert, AlertManager
from config import LEFT_EYE, MODEL_PATH, MODEL_URL, MOUTH, RIGHT_EYE, Settings
from eye_tracking import EARCalibrator, EyeStatus, EyeTracker
from utils.geometry import eye_aspect_ratio, mouth_aspect_ratio
from yawn_detection import YawnDetector, YawnStatus


class ModelDownloadError(RuntimeError):
    """Raised when the FaceLandmarker model file is missing and cannot be downloaded."""


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Return the path of face_landmarker.task, downloading it (~4 MB) on first run."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".download")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download the face model ({exc}).\n"
            f"Download it manually from:\n{MODEL_URL}\n"
            f"and save it as:\n{path}"
        ) from exc
    return path


@dataclass
class FaceResult:
    face_found: bool
    ear: float = 0.0
    left_ear: float = 0.0
    right_ear: float = 0.0
    mar: float = 0.0
    landmarks: Optional[np.ndarray] = None   # (N, 2) pixel coordinates


class FaceAnalyzer:
    """Wraps MediaPipe's FaceLandmarker (Tasks API) in VIDEO mode (tracks between frames)."""

    def __init__(self, model_path: Path = MODEL_PATH):
        model_file = ensure_model(model_path)
        # Passing the bytes (instead of a path) avoids MediaPipe failing on
        # Windows user folders that contain non-ASCII characters.
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_file.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def process(self, frame_bgr: np.ndarray) -> FaceResult:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.monotonic() * 1000)
        ts = max(ts, self._last_ts_ms + 1)          # timestamps must strictly increase
        self._last_ts_ms = ts
        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.face_landmarks:
            return FaceResult(face_found=False)

        pts = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float32)
        left = eye_aspect_ratio(pts[LEFT_EYE])
        right = eye_aspect_ratio(pts[RIGHT_EYE])
        return FaceResult(True, (left + right) / 2.0, left, right,
                          mouth_aspect_ratio(pts[MOUTH]), pts)

    def close(self) -> None:
        self._landmarker.close()


@dataclass
class FrameAnalysis:
    face: FaceResult
    eye: EyeStatus
    yawn: YawnStatus
    status: str                              # Normal | Drowsy | Possible Sleep | No Face | Calibrating
    ear_threshold: float
    calibration_progress: float = 1.0
    alert: Optional[Alert] = None            # NEW alert fired on this frame
    active_alert: Optional[Alert] = None     # alert still being displayed
    events: list[str] = field(default_factory=list)  # DROWSY_EVENT / SLEEP_EVENT / YAWN_EVENT


class DrowsinessMonitor:
    """Runs one frame through: landmarks -> EAR/MAR -> trackers -> alerts. Keeps counters."""

    def __init__(self, settings: Settings, analyzer, alerts: AlertManager):
        self.s = settings
        self.analyzer = analyzer            # anything with .process(frame) -> FaceResult
        self.alerts = alerts
        self.eye_tracker = EyeTracker(settings)
        self.yawn_detector = YawnDetector(settings)
        self.calibrator: Optional[EARCalibrator] = (
            EARCalibrator(settings) if settings.auto_calibrate else None)
        self.drowsy_events = self.sleep_events = self.yawn_events = self.alert_count = 0

    def process(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> FrameAnalysis:
        now = time.monotonic() if now is None else now
        face = self.analyzer.process(frame_bgr)

        if not face.face_found:
            # No face: never count it as "eyes closed" - just reset the timers.
            self.eye_tracker.reset()
            self.yawn_detector.reset()
            return FrameAnalysis(face, EyeStatus(), YawnStatus(), "No Face",
                                 self.eye_tracker.threshold,
                                 active_alert=self.alerts.active_alert(now))

        if self.calibrator is not None:
            self.calibrator.add(face.ear, now)
            if not self.calibrator.is_done(now):
                return FrameAnalysis(face, EyeStatus(state="Open"), YawnStatus(),
                                     "Calibrating", self.eye_tracker.threshold,
                                     self.calibrator.progress(now))
            self.eye_tracker.threshold = self.calibrator.threshold()
            self.calibrator = None          # calibration finished

        eye = self.eye_tracker.update(face.ear, now)
        yawn = self.yawn_detector.update(face.mar, now)

        events = []
        if eye.new_drowsy_event:
            self.drowsy_events += 1
            events.append("DROWSY_EVENT")
        if eye.new_sleep_event:
            self.sleep_events += 1
            events.append("SLEEP_EVENT")
        if yawn.new_yawn_event:
            self.yawn_events += 1
            events.append("YAWN_EVENT")

        alert = self.alerts.evaluate(eye, yawn, now)
        if alert:
            self.alert_count += 1

        status = "Possible Sleep" if eye.sleeping else "Drowsy" if eye.drowsy else "Normal"
        return FrameAnalysis(face, eye, yawn, status, self.eye_tracker.threshold,
                             alert=alert, active_alert=self.alerts.active_alert(now),
                             events=events)
