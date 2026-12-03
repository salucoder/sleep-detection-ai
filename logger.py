"""CSV session logging + helpers to load / summarise saved sessions."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config import LOGS_DIR

COLUMNS = ["timestamp", "eye_state", "ear", "mar", "closure_duration_s",
           "drowsiness_status", "yawning", "event", "alert"]


class SessionLogger:
    """Writes one CSV per monitoring session. Regular samples are throttled
    (default every 0.5 s); rows that carry an event or alert are always written."""

    def __init__(self, logs_dir: Path = LOGS_DIR, interval: float = 0.5):
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.path = logs_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self.interval = interval
        self._last_write = -1e9
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()

    def log(self, now: float, eye_state: str, ear: float, mar: float, closure: float,
            status: str, yawning: bool, event: str = "", alert: str = "") -> None:
        if not event and not alert and now - self._last_write < self.interval:
            return
        self._last_write = now
        self._writer.writerow([
            datetime.now().isoformat(sep=" ", timespec="milliseconds"),
            eye_state, f"{ear:.4f}", f"{mar:.4f}", f"{closure:.2f}",
            status, "Yes" if yawning else "No", event, alert,
        ])
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def list_sessions(logs_dir: Path = LOGS_DIR) -> list[Path]:
    """Saved session files, newest first."""
    return sorted(logs_dir.glob("session_*.csv"), reverse=True)


def load_session(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"duration_s": 0.0, "drowsy_events": 0, "sleep_events": 0,
                "yawn_events": 0, "alerts": 0, "max_closure_s": 0.0}
    return {
        "duration_s": float((df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()),
        "drowsy_events": int((df["event"] == "DROWSY_EVENT").sum()),
        "sleep_events": int((df["event"] == "SLEEP_EVENT").sum()),
        "yawn_events": int((df["event"] == "YAWN_EVENT").sum()),
        "alerts": int((df["alert"] != "").sum()),
        "max_closure_s": float(df["closure_duration_s"].max()),
    }
