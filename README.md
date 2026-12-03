# Sleep Detection AI Agent

Real-time drowsiness monitor: webcam -> MediaPipe FaceLandmarker -> EAR/MAR -> time-based state machines -> alerts, CSV logs and a Streamlit dashboard. Runs on a normal laptop CPU.

> **Not a medical device.** It detects *visual drowsiness cues* (long eye closure, yawning). It cannot diagnose sleep, fatigue disorders or sleep stages.

## Architecture

```
Webcam (OpenCV)
   |  frame
   v
detection.FaceAnalyzer ---> landmarks -> EAR (utils/geometry) + MAR
   |
   v
detection.DrowsinessMonitor
   |-- eye_tracking.EARCalibrator   learns your open-eye EAR (first 4 s)
   |-- eye_tracking.EyeTracker      Open/Closed, closure seconds, drowsy / sleep events
   |-- yawn_detection.YawnDetector  MAR held > 1.5 s = yawn; repeated-yawn count
   '-- alert_system.AlertManager    severity + cooldown + alarm sound
   |  FrameAnalysis
   v
app.py (Streamlit): live video, cards, EAR chart, history  --> logger.SessionLogger -> logs/session_*.csv
```

| File | Job |
|---|---|
| `config.py` | paths, landmark indices, all thresholds (`Settings`) |
| `utils/geometry.py` | EAR / MAR formulas (pure NumPy) |
| `utils/drawing.py` | overlay on the video frame |
| `utils/generate_alarm.py` | creates `assets/alarm.wav` |
| `detection.py` | MediaPipe wrapper + per-frame pipeline |
| `eye_tracking.py` | closure timing, calibration |
| `yawn_detection.py` | yawn logic |
| `alert_system.py` | alert rules + sound |
| `logger.py` | CSV logging, loading, summaries |
| `app.py` | dashboard |
| `tests/test_logic.py` | 13 unit tests of the logic |

## Install and run (VS Code, Windows)

Use **Python 3.10, 3.11 or 3.12** (MediaPipe wheels). Open the folder in VS Code, then in the terminal (PowerShell):

```powershell
python -m venv venv
venv\Scripts\activate          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
streamlit run app.py
```
In VS Code choose the interpreter: `Ctrl+Shift+P` -> *Python: Select Interpreter* -> `venv`.

First start downloads `face_landmarker.task` (~4 MB) into `assets/`. If you are offline, download it from
`https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` and save it as `assets/face_landmarker.task`.

Check the logic any time: `python -m pytest -q`

## How detection works
- **EAR** = (|p2-p6| + |p3-p5|) / (2|p1-p4|) per eye, averaged. Open ~0.25-0.35, closed < 0.15.
- The closed threshold is **calibrated per person** (0.7 x your median open-eye EAR, clamped 0.15-0.28). Keep your eyes open for the first 4 s.
- Blinks last ~0.1-0.4 s, so alerts are **duration-based**: drowsy at >= 1.5 s closed, possible sleep at >= 3 s (adjustable).
- **MAR** = mean lip gap / mouth width. A yawn = MAR > 0.6 for >= 1.5 s. 3 yawns in 10 min = "repeated".
- 3 drowsy episodes in 5 min = "repeated drowsiness".
- **Cooldown**: 10 s between alerts; a *more serious* alert (e.g. possible sleep) may interrupt it.
- **No face** never counts as closed eyes; timers reset.

## Troubleshooting
| Problem | Fix |
|---|---|
| `Cannot open camera` | Close Zoom/Teams/browser tabs using the camera; Windows Settings -> Privacy -> Camera -> allow desktop apps; try camera index 1 |
| `No module named ...` | venv not active, or `pip install -r requirements.txt` not run |
| MediaPipe install fails | Wrong Python (3.13+ / 32-bit). Use 64-bit 3.10-3.12 |
| `module 'mediapipe' has no attribute 'solutions'` | Old tutorial code. This project uses the current Tasks API |
| numpy version conflict | `pip install -U mediapipe opencv-python numpy` in a fresh venv |
| No alarm sound | Check Windows volume/output device; the app falls back to `winsound` and shows a warning |
| Low FPS / lag | Close other apps; lower resolution in `config.py` |
| False "closed" while looking down | Expected limitation - see below |

## Limitations (read before trusting it)
- Looking down (phone, keyboard) shrinks the apparent eye opening and can read as "closed".
- Glasses glare, heavy tilt, side-profile faces, hair/hand covering eyes, and very dim or backlit rooms reduce landmark accuracy.
- People can be drowsy with open eyes (microsleeps with a fixed stare), and can close their eyes without being asleep.
- Thresholds vary per person; calibration helps but is not perfect. Single webcam, single face.
- Yawn detection confuses wide laughing or singing with yawning.
- Not validated clinically or for safety-critical use (e.g. driving).

## Final testing checklist
Run each with the dashboard open, then check the CSV in `logs/`.
- [ ] Start: 4 s "Calibrating", then "Normal". EAR ~0.25-0.35 with eyes open.
- [ ] Normal blinking for 30 s: **no** alerts, event counters stay 0.
- [ ] Close eyes ~1 s: no alert. Close ~2 s: Drowsy + alarm + 1 drowsiness event.
- [ ] Keep eyes closed 4+ s: "Possible Sleep", louder-priority alert, then repeats only every cooldown.
- [ ] Reopen eyes: status returns to Normal, closure timer resets.
- [ ] Move head left/right/closer/farther: tracking holds, no false events.
- [ ] Leave the frame 5 s: "No Face", no closure counted; return -> recovers.
- [ ] Yawn widely for 2 s: yawning event +1; talking normally does not trigger it.
- [ ] Dim room and bright window behind you: note whether EAR becomes unstable; re-calibrate.
- [ ] Try with and without glasses.
- [ ] Stop: report appears, CSV downloads and opens in Excel.
