"""Eye-closure tracking: turns a stream of EAR values into blink / drowsy / sleep states."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import Settings


@dataclass
class EyeStatus:
    state: str = "Unknown"            # "Open" | "Closed" | "Unknown" (no face)
    closure_duration: float = 0.0     # seconds of the current uninterrupted closure
    drowsy: bool = False              # closure >= drowsy_closure_sec
    sleeping: bool = False            # closure >= sleep_closure_sec
    new_drowsy_event: bool = False    # True only on the frame a closure first becomes "drowsy"
    new_sleep_event: bool = False     # True only on the frame it first becomes "possible sleep"


class EyeTracker:
    """Time-based state machine. Blinks (<~0.4 s) never reach the drowsy threshold."""

    def __init__(self, settings: Settings):
        self.s = settings
        self.threshold = settings.ear_threshold
        self.reset()

    def reset(self) -> None:
        self._closed_since: Optional[float] = None
        self._open_since: Optional[float] = None   # start of a possible re-opening
        self._drowsy_fired = False
        self._sleep_fired = False

    def update(self, ear: float, now: float) -> EyeStatus:
        closed = ear < self.threshold
        if closed:
            self._open_since = None
            if self._closed_since is None:
                self._closed_since = now
                self._drowsy_fired = self._sleep_fired = False
        elif self._closed_since is not None:
            # Eyes look open: only end the closure after a short grace period,
            # so a single noisy frame does not reset the timer.
            if self._open_since is None:
                self._open_since = now
            if now - self._open_since >= self.s.reopen_grace_sec:
                self._closed_since = self._open_since = None

        duration = 0.0
        if self._closed_since is not None:
            end = self._open_since if self._open_since is not None else now
            duration = end - self._closed_since

        drowsy = self._closed_since is not None and duration >= self.s.drowsy_closure_sec
        sleeping = self._closed_since is not None and duration >= self.s.sleep_closure_sec
        new_drowsy = drowsy and not self._drowsy_fired
        new_sleep = sleeping and not self._sleep_fired
        self._drowsy_fired = self._drowsy_fired or drowsy
        self._sleep_fired = self._sleep_fired or sleeping

        return EyeStatus("Closed" if closed else "Open", duration, drowsy, sleeping,
                         new_drowsy, new_sleep)


class EARCalibrator:
    """Learns the user's normal open-eye EAR (median over a few seconds)
    because EAR differs between people, glasses, camera angle and lighting."""

    def __init__(self, settings: Settings):
        self.s = settings
        self._samples: list[float] = []
        self._start: Optional[float] = None

    def add(self, ear: float, now: float) -> None:
        if self._start is None:
            self._start = now
        self._samples.append(ear)

    def progress(self, now: float) -> float:
        if self._start is None:
            return 0.0
        return min(1.0, (now - self._start) / self.s.calibration_seconds)

    def is_done(self, now: float) -> bool:
        return self._start is not None and now - self._start >= self.s.calibration_seconds

    def threshold(self) -> float:
        """Calibrated threshold, or the configured fallback if there was too little data."""
        if len(self._samples) < 10:
            return self.s.ear_threshold
        value = self.s.calibration_ratio * float(np.median(self._samples))
        return float(np.clip(value, self.s.ear_threshold_min, self.s.ear_threshold_max))
