"""Alerts: decides WHEN to alert (cooldown, severity) and plays the alarm sound."""
from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from config import ALARM_PATH, Settings
from eye_tracking import EyeStatus
from yawn_detection import YawnStatus


class AlertType(str, Enum):
    PROLONGED_CLOSURE = "Prolonged eye closure"
    POSSIBLE_SLEEP = "Possible sleep"
    REPEATED_DROWSINESS = "Repeated drowsiness"
    REPEATED_YAWNING = "Repeated yawning"


LEVEL_RANK = {"warning": 1, "high": 2, "critical": 3}


@dataclass
class Alert:
    type: AlertType
    message: str
    level: str          # "warning" | "high" | "critical"
    time: float         # monotonic time it fired


class SoundPlayer:
    """Non-blocking alarm. Uses pygame; falls back to winsound on Windows."""

    def __init__(self, path=ALARM_PATH, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        self.backend = "none"
        self.error: Optional[str] = None
        self._sound = None
        if not enabled:
            return
        if not path.exists():
            from utils.generate_alarm import generate_alarm
            generate_alarm(path)
        try:
            import pygame
            pygame.mixer.init()
            self._sound = pygame.mixer.Sound(str(path))
            self.backend = "pygame"
        except Exception as exc:  # no audio device, missing pygame, ...
            self.error = f"pygame audio unavailable ({exc})"
            if sys.platform == "win32":
                self.backend = "winsound"

    def play(self) -> None:
        if not self.enabled:
            return
        try:
            if self.backend == "pygame":
                self._sound.play()
            elif self.backend == "winsound":
                import winsound
                winsound.PlaySound(str(self.path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as exc:
            self.error = f"alarm playback failed ({exc})"


class AlertManager:
    """Picks the most serious active condition and applies a global cooldown.
    A MORE serious alert may interrupt the cooldown; equal/lower ones may not."""

    def __init__(self, settings: Settings, sound: Optional[SoundPlayer] = None):
        self.s = settings
        self.sound = sound
        self._drowsy_times: deque[float] = deque()
        self._last: Optional[Alert] = None

    def evaluate(self, eye: EyeStatus, yawn: YawnStatus, now: float) -> Optional[Alert]:
        """Return a NEW alert if one fires on this frame, else None."""
        if eye.new_drowsy_event:
            self._drowsy_times.append(now)
        while self._drowsy_times and now - self._drowsy_times[0] > self.s.repeated_drowsy_window_sec:
            self._drowsy_times.popleft()

        candidate = None
        if eye.sleeping:
            candidate = Alert(AlertType.POSSIBLE_SLEEP,
                              f"Possible sleep: eyes closed for {eye.closure_duration:.1f} s. Wake up!",
                              "critical", now)
        elif eye.new_drowsy_event and len(self._drowsy_times) >= self.s.repeated_drowsy_count:
            candidate = Alert(AlertType.REPEATED_DROWSINESS,
                              f"{len(self._drowsy_times)} drowsiness episodes in the last "
                              f"{self.s.repeated_drowsy_window_sec / 60:.0f} min. Take a break.",
                              "high", now)
        elif eye.drowsy:
            candidate = Alert(AlertType.PROLONGED_CLOSURE,
                              f"Eyes closed for {eye.closure_duration:.1f} s. Stay alert!",
                              "warning", now)
        elif yawn.new_yawn_event and yawn.repeated:
            candidate = Alert(AlertType.REPEATED_YAWNING,
                              f"Frequent yawning ({yawn.recent_count} recently). You may be tired.",
                              "warning", now)
        if candidate is None:
            return None

        in_cooldown = self._last is not None and now - self._last.time < self.s.alert_cooldown_sec
        more_serious = (self._last is not None
                        and LEVEL_RANK[candidate.level] > LEVEL_RANK[self._last.level])
        if in_cooldown and not more_serious:
            return None

        self._last = candidate
        if self.sound is not None:
            self.sound.play()
        return candidate

    def active_alert(self, now: float) -> Optional[Alert]:
        """The last alert, while it should still be shown on screen."""
        if self._last is not None and now - self._last.time < self.s.alert_display_sec:
            return self._last
        return None
