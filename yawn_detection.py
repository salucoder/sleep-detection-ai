"""Yawn detection from Mouth Aspect Ratio (MAR): a wide-open mouth held for >= yawn_min_sec."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from config import Settings


@dataclass
class YawnStatus:
    mouth_open: bool = False       # MAR above threshold right now
    is_yawning: bool = False       # open long enough to count as a yawn
    new_yawn_event: bool = False   # True only on the frame a yawn is first confirmed
    recent_count: int = 0          # yawns inside the repeat window
    repeated: bool = False         # recent_count >= repeated_yawn_count


class YawnDetector:
    def __init__(self, settings: Settings):
        self.s = settings
        self._events: deque[float] = deque()
        self.reset()

    def reset(self) -> None:
        self._open_since: Optional[float] = None
        self._last_open = -1e9
        self._fired = False

    def update(self, mar: float, now: float) -> YawnStatus:
        opened = mar > self.s.mar_threshold
        if opened:
            self._last_open = now
        # Keep the mouth "open" through very short dips in MAR.
        active = opened or (self._open_since is not None
                            and now - self._last_open < self.s.yawn_grace_sec)

        is_yawning = new_event = False
        if active:
            if self._open_since is None:
                self._open_since = now
                self._fired = False
            if now - self._open_since >= self.s.yawn_min_sec:
                is_yawning = True
                if not self._fired:
                    self._fired = new_event = True
                    self._events.append(now)
        else:
            self._open_since = None

        while self._events and now - self._events[0] > self.s.repeated_yawn_window_sec:
            self._events.popleft()
        count = len(self._events)
        return YawnStatus(opened, is_yawning, new_event, count,
                          count >= self.s.repeated_yawn_count)
