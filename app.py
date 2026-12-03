"""Sleep Detection AI Agent - Streamlit dashboard.  Run: streamlit run app.py"""
from __future__ import annotations

import time
from collections import deque

import streamlit as st

st.set_page_config(page_title="Sleep Detection AI Agent", page_icon="😴", layout="wide")

# Friendly message instead of a traceback when a dependency is missing.
try:
    import cv2
    import pandas as pd
    import plotly.graph_objects as go

    from alert_system import AlertManager, SoundPlayer
    from config import APP_TITLE, Settings
    from detection import DrowsinessMonitor, FaceAnalyzer, ModelDownloadError
    from logger import SessionLogger, list_sessions, load_session, summarize
    from utils.drawing import draw_overlay
except ImportError as exc:
    st.error(f"Missing dependency: **{exc.name}**. Run `pip install -r requirements.txt` "
             "inside your virtual environment, then restart the app.")
    st.stop()

CSS = """
<style>
.block-container {padding-top: 1.6rem;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:6px 0 14px;}
.card {border:1px solid rgba(128,128,128,.28); border-left:5px solid #888; border-radius:10px;
       padding:12px 14px; background:rgba(128,128,128,.07);}
.card .label {font-size:.72rem; letter-spacing:.06em; text-transform:uppercase; opacity:.7;}
.card .value {font-size:1.55rem; font-weight:700; line-height:1.25;}
.card.ok {border-left-color:#2e9e5b;} .card.warn {border-left-color:#f0a020;}
.card.bad {border-left-color:#e03c3c;} .card.info {border-left-color:#3b82f6;}
.banner {border-radius:10px; padding:14px 16px; font-weight:700; font-size:1.15rem; margin-bottom:10px;}
.banner.ok {background:rgba(46,158,91,.18); border:1px solid #2e9e5b;}
.banner.warn {background:rgba(240,160,32,.20); border:1px solid #f0a020;}
.banner.bad {background:rgba(224,60,60,.22); border:1px solid #e03c3c;}
.banner.info {background:rgba(59,130,246,.18); border:1px solid #3b82f6;}
.banner.idle {background:rgba(128,128,128,.15); border:1px solid #888;}
.alertbox {border-radius:10px; padding:12px 16px; background:#e03c3c; color:#fff; font-weight:700;}
</style>
"""
STATUS_TONE = {"Normal": "ok", "Drowsy": "warn", "Possible Sleep": "bad",
               "No Face": "idle", "Calibrating": "info"}


# ----------------------------------------------------------------- helpers
def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def cards_html(items) -> str:
    cells = "".join(f'<div class="card {tone}"><div class="label">{label}</div>'
                    f'<div class="value">{value}</div></div>' for label, value, tone in items)
    return f'<div class="grid">{cells}</div>'


def banner_html(status: str) -> str:
    icon = {"Normal": "🟢", "Drowsy": "🟠", "Possible Sleep": "🔴",
            "No Face": "⚪", "Calibrating": "🔵"}.get(status, "⚪")
    return f'<div class="banner {STATUS_TONE.get(status, "idle")}">{icon} Status: {status}</div>'


def ear_figure(times, ears, threshold, height=230) -> go.Figure:
    fig = go.Figure(go.Scatter(x=list(times), y=list(ears), mode="lines",
                               line=dict(width=2, color="#3b82f6"), name="EAR"))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#e03c3c",
                  annotation_text="closed threshold")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      title="Eye Aspect Ratio (last 60 s)", yaxis_range=[0, 0.5],
                      xaxis_title="seconds", showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def open_camera(s: Settings):
    """Open the webcam; DirectShow is faster/more reliable on Windows."""
    cap = cv2.VideoCapture(s.camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(s.camera_index)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.frame_height)
    return cap


def start_cb():
    st.session_state.running = True
    st.session_state.error = None


def stop_cb():
    st.session_state.running = False


def fail(message: str):
    """Stop monitoring and show `message` on the idle screen."""
    st.session_state.error = message
    st.session_state.running = False
    st.rerun()


# ----------------------------------------------------------------- sidebar
def sidebar_settings(locked: bool) -> Settings:
    sb, s = st.sidebar, Settings()
    sb.header("⚙️ Settings")
    if locked:
        sb.caption("Settings are locked while monitoring. Press Stop to change them.")
    s.camera_index = int(sb.number_input("Camera index", 0, 5, 0, disabled=locked))
    s.auto_calibrate = sb.checkbox("Auto-calibrate eye threshold (first 4 s, keep eyes open)",
                                   True, disabled=locked)
    s.ear_threshold = sb.slider("EAR closed-eye threshold (fallback)", 0.10, 0.35,
                                s.ear_threshold, 0.01, disabled=locked)
    s.drowsy_closure_sec = sb.slider("Drowsy after eyes closed (s)", 0.5, 5.0,
                                     s.drowsy_closure_sec, 0.1, disabled=locked)
    s.sleep_closure_sec = sb.slider("Possible sleep after eyes closed (s)", 1.0, 10.0,
                                    s.sleep_closure_sec, 0.5, disabled=locked)
    if s.sleep_closure_sec <= s.drowsy_closure_sec:
        s.sleep_closure_sec = s.drowsy_closure_sec + 0.5
    s.mar_threshold = sb.slider("MAR yawn threshold", 0.30, 1.00, s.mar_threshold, 0.05,
                                disabled=locked)
    s.yawn_min_sec = sb.slider("Yawn minimum duration (s)", 0.5, 4.0, s.yawn_min_sec, 0.1,
                               disabled=locked)
    s.alert_cooldown_sec = sb.slider("Alert cooldown (s)", 3.0, 60.0, s.alert_cooldown_sec, 1.0,
                                     disabled=locked)
    s.sound_enabled = sb.checkbox("Alarm sound", True, disabled=locked)
    sb.divider()
    sb.caption("⚠️ This is a webcam heuristic for drowsiness cues. It is NOT a medical device "
               "and cannot diagnose sleep or sleep stages.")
    return s


# ----------------------------------------------------------------- live monitoring
def monitoring_view(s: Settings) -> None:
    # --- set up (any failure -> readable message on the idle screen)
    try:
        analyzer = FaceAnalyzer()
    except ModelDownloadError as exc:
        fail(str(exc))
    except Exception as exc:
        fail(f"Could not start the face-landmark model: {exc}")
    cap = open_camera(s)
    if cap is None:
        analyzer.close()
        fail(f"Cannot open camera {s.camera_index}. Close other apps using the webcam "
             "(Zoom, Teams, browser tabs), check Windows camera privacy settings, "
             "or try another camera index.")

    sound = SoundPlayer(enabled=s.sound_enabled)
    monitor = DrowsinessMonitor(s, analyzer, AlertManager(s, sound))
    logger = SessionLogger(interval=s.log_interval_sec)
    st.session_state.last_session = str(logger.path)

    # --- layout: placeholders are filled inside the loop
    left, right = st.columns([3, 2], gap="large")
    video_ph = left.empty()
    status_ph, alert_ph, chart_ph = right.empty(), right.empty(), right.empty()
    cards_ph = st.empty()
    st.subheader("Event history")
    history_ph = st.empty()
    if sound.error and s.sound_enabled:
        st.warning(f"Sound problem: {sound.error}. Visual alerts still work.")

    history: list[dict] = []
    ear_trace: deque = deque(maxlen=300)          # ~60 s sampled at 5 Hz
    t0 = last_frame = last_trace = last_ui = last_chart = time.monotonic()
    fps, chart_n, read_failures = 0.0, 0, 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                read_failures += 1
                if read_failures > 60:
                    break
                time.sleep(0.02)
                continue
            read_failures = 0
            frame = cv2.flip(frame, 1)                       # mirror view
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last_frame, 1e-3)
            last_frame = now

            r = monitor.process(frame, now)

            # --- log
            event = "|".join(r.events)
            if r.face.face_found:
                logger.log(now, r.eye.state, r.face.ear, r.face.mar, r.eye.closure_duration,
                           r.status, r.yawn.is_yawning, event, r.alert.message if r.alert else "")
            else:
                logger.log(now, "Unknown", 0.0, 0.0, 0.0, r.status, False, event,
                           r.alert.message if r.alert else "")
            wall = time.strftime("%H:%M:%S")
            for ev in r.events:
                history.append({"time": wall, "event": ev.replace("_", " ").title(),
                                "detail": f"closure {r.eye.closure_duration:.1f}s"
                                          if "YAWN" not in ev else f"MAR {r.face.mar:.2f}"})
            if r.alert:
                history.append({"time": wall, "event": "ALERT", "detail": r.alert.message})
            if r.events or r.alert:
                history_ph.dataframe(pd.DataFrame(history[::-1][:15]), hide_index=True,
                                     width="stretch")

            # --- video
            draw_overlay(frame, r.face, r.eye.state == "Closed", r.yawn.mouth_open,
                         r.status, r.active_alert is not None, fps)
            video_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB",
                           output_format="JPEG", width="stretch")

            # --- EAR trace
            if r.face.face_found and now - last_trace >= 0.2:
                ear_trace.append((now - t0, r.face.ear))
                last_trace = now

            # --- cards / banners (5x per second)
            if now - last_ui >= 0.2:
                last_ui = now
                status_ph.markdown(banner_html(r.status), unsafe_allow_html=True)
                if r.status == "Calibrating":
                    alert_ph.info(f"Calibrating… keep your eyes open and look at the camera "
                                  f"({r.calibration_progress * 100:.0f}%)")
                elif r.active_alert:
                    alert_ph.markdown(f'<div class="alertbox">🚨 {r.active_alert.type.value}: '
                                      f'{r.active_alert.message}</div>', unsafe_allow_html=True)
                else:
                    alert_ph.empty()
                closed = r.eye.state == "Closed"
                cards_ph.markdown(cards_html([
                    ("Eye state", r.eye.state, "bad" if closed else "ok" if r.face.face_found else "idle"),
                    ("Drowsiness", r.status, STATUS_TONE.get(r.status, "idle")),
                    ("EAR", f"{r.face.ear:.3f}" if r.face.face_found else "–", "info"),
                    ("MAR", f"{r.face.mar:.3f}" if r.face.face_found else "–",
                     "warn" if r.yawn.mouth_open else "info"),
                    ("Eyes closed for", f"{r.eye.closure_duration:.1f} s",
                     "bad" if r.eye.sleeping else "warn" if r.eye.drowsy else "ok"),
                    ("Drowsiness events", monitor.drowsy_events, "warn" if monitor.drowsy_events else "ok"),
                    ("Yawning events", monitor.yawn_events, "warn" if monitor.yawn_events else "ok"),
                    ("Session time", fmt_time(now - t0), "info"),
                ]), unsafe_allow_html=True)

            # --- chart (1x per second)
            if now - last_chart >= 1.0 and ear_trace:
                last_chart = now
                chart_n += 1
                xs, ys = zip(*ear_trace)
                chart_ph.plotly_chart(ear_figure([x - xs[-1] for x in xs], ys, r.ear_threshold),
                                      key=f"ear_live_{chart_n}", width="stretch")
    finally:
        # Runs on Stop (Streamlit interrupts the script), camera failure, or any error.
        cap.release()
        analyzer.close()
        logger.close()

    fail("The camera stopped delivering frames. Check that it is still connected "
         "and not used by another program.")


# ----------------------------------------------------------------- idle: reports
def report_view() -> None:
    if st.session_state.get("error"):
        st.error(st.session_state.error)
    sessions = list_sessions()
    if not sessions:
        st.info("Press **▶ Start Monitoring** to begin. The first run downloads a ~4 MB face "
                "model; then sit facing the camera with your eyes open for the 4-second calibration.")
        return

    st.subheader("📄 Session reports")
    names = [p.name for p in sessions]
    default = 0
    last = st.session_state.get("last_session")
    if last and last.split("\\")[-1].split("/")[-1] in names:
        default = names.index(last.split("\\")[-1].split("/")[-1])
    choice = st.selectbox("Session", names, index=default)
    path = sessions[names.index(choice)]
    df = load_session(path)
    if df.empty:
        st.warning("This session has no rows yet.")
        return

    sm = summarize(df)
    st.markdown(cards_html([
        ("Duration", fmt_time(sm["duration_s"]), "info"),
        ("Drowsiness events", sm["drowsy_events"], "warn" if sm["drowsy_events"] else "ok"),
        ("Possible sleep events", sm["sleep_events"], "bad" if sm["sleep_events"] else "ok"),
        ("Yawning events", sm["yawn_events"], "warn" if sm["yawn_events"] else "ok"),
        ("Alerts raised", sm["alerts"], "warn" if sm["alerts"] else "ok"),
        ("Longest closure", f'{sm["max_closure_s"]:.1f} s', "bad" if sm["max_closure_s"] >= 3 else "info"),
    ]), unsafe_allow_html=True)

    face_rows = df[df["eye_state"].isin(["Open", "Closed"])]
    fig = go.Figure(go.Scatter(x=face_rows["timestamp"], y=face_rows["ear"], mode="lines",
                               line=dict(width=1.5, color="#3b82f6"), name="EAR"))
    ev = df[df["event"] != ""]
    if not ev.empty:
        fig.add_trace(go.Scatter(x=ev["timestamp"], y=ev["ear"], mode="markers", text=ev["event"],
                                 marker=dict(size=11, color="#e03c3c", symbol="x"), name="Events"))
    fig.update_layout(title="EAR over the session", height=320, margin=dict(l=10, r=10, t=40, b=10),
                      yaxis_title="EAR", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

    tab_events, tab_raw = st.tabs(["Events & alerts", "All samples"])
    with tab_events:
        shown = df[(df["event"] != "") | (df["alert"] != "")]
        if shown.empty:
            st.success("No drowsiness events or alerts in this session.")
        else:
            st.dataframe(shown, hide_index=True, width="stretch")
    with tab_raw:
        st.dataframe(df, hide_index=True, width="stretch")

    st.download_button("⬇ Download Report (CSV)", data=path.read_bytes(), file_name=path.name,
                       mime="text/csv")


# ----------------------------------------------------------------- main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("running", False)
    st.session_state.setdefault("error", None)
    running = st.session_state.running

    st.title(f"😴 {APP_TITLE}")
    st.caption("Real-time eye-closure and yawn monitoring with MediaPipe + OpenCV. "
               "Runs locally; video is never uploaded or saved.")
    settings = sidebar_settings(locked=running)

    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("▶ Start Monitoring", on_click=start_cb, disabled=running, type="primary",
              width="stretch")
    b2.button("⏹ Stop Monitoring", on_click=stop_cb, disabled=not running, width="stretch")

    if running:
        monitoring_view(settings)
    else:
        st.markdown(banner_html("No Face").replace("Status: No Face", "Status: Idle"),
                    unsafe_allow_html=True)
        report_view()


main()
