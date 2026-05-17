import asyncio
import os
import threading

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from database import engine, SessionLocal, get_db
from models import Base, Camera
from routers import cameras, regions, alerts, ai
from services.ws_manager import alert_ws_manager
from services.camera_thread import camera_threads, start_camera_thread, latest_frames, latest_frames_lock, annotated_frames, annotated_frames_lock, detection_stats, detection_stats_lock
from services.alert_engine import AlertEngineThread, set_main_loop

Base.metadata.create_all(bind=engine)

app = FastAPI(title="园区智能视频监控监测系统")

app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")

app.include_router(cameras.router)
app.include_router(regions.router)
app.include_router(alerts.router)
app.include_router(ai.router)

alert_engine = AlertEngineThread()


@app.on_event("startup")
def startup():
    set_main_loop(asyncio.get_event_loop())
    alert_engine.start()
    db = SessionLocal()
    try:
        enabled_cameras = db.query(Camera).filter(Camera.enabled == True).all()
        for cam in enabled_cameras:
            start_camera_thread(cam, db)
    finally:
        db.close()


@app.on_event("shutdown")
def shutdown():
    alert_engine.stop()
    for cam_id in list(camera_threads.keys()):
        from services.camera_thread import stop_camera_thread
        stop_camera_thread(cam_id)


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/alerts", response_class=HTMLResponse)
async def alerts_page():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "alerts.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/cameras", response_class=HTMLResponse)
async def cameras_page():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "cameras.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/editor", response_class=HTMLResponse)
async def editor_page():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "editor.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/voice", response_class=HTMLResponse)
async def voice_control_page():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "voice_control.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/ai", response_class=HTMLResponse)
async def ai_assistant_page():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "ai_assistant.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/stream/{camera_id}")
async def stream_camera(camera_id: int):
    async def generate():
        while True:
            with annotated_frames_lock:
                frame = annotated_frames.get(camera_id)
            if frame is not None:
                frame_copy = frame.copy()
            else:
                with latest_frames_lock:
                    raw = latest_frames.get(camera_id)
                frame_copy = raw.copy() if raw is not None else None
            if frame_copy is not None:
                _, jpeg = cv2.imencode('.jpg', frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 70])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            await asyncio.sleep(0.033)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/stats")
async def get_detection_stats():
    with detection_stats_lock:
        return {str(k): v for k, v in detection_stats.items()}


@app.post("/api/cameras/{camera_id}/capture_bg")
async def capture_background(camera_id: int):
    with latest_frames_lock:
        frame = latest_frames.get(camera_id)
    if frame is None:
        return {"detail": "当前无画面", "success": False}
    bg_dir = os.path.join(os.path.dirname(__file__), "static", "backgrounds")
    os.makedirs(bg_dir, exist_ok=True)
    filepath = os.path.join(bg_dir, f"camera_{camera_id}.jpg")
    cv2.imwrite(filepath, frame)
    return {"detail": "背景图已截取", "success": True, "path": f"/static/backgrounds/camera_{camera_id}.jpg"}


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    await alert_ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        alert_ws_manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
