import threading
import time
import logging
import queue
import psutil

import cv2

from services.alert_engine import detection_queue
from services.video_understanding import analyze_frame

logger = logging.getLogger(__name__)

latest_frames: dict[int, any] = {}
latest_frames_lock = threading.Lock()

annotated_frames: dict[int, any] = {}
annotated_frames_lock = threading.Lock()

detection_stats: dict[int, dict] = {}
detection_stats_lock = threading.Lock()

camera_threads: dict[int, "CameraThread"] = {}

MEMORY_THRESHOLD = 80
CPU_THRESHOLD = 70
MONITOR_INTERVAL = 30

_next_track_id = 1
_track_id_lock = threading.Lock()

def _get_next_track_id():
    global _next_track_id
    with _track_id_lock:
        tid = _next_track_id
        _next_track_id += 1
        return tid

def _iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1g, y1g, x2g, y2g = box2
    
    x1i = max(x1, x1g)
    y1i = max(y1, y1g)
    x2i = min(x2, x2g)
    y2i = min(y2, y2g)
    
    if x2i < x1i or y2i < y1i:
        return 0.0
    
    area_i = (x2i - x1i) * (y2i - y1i)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2g - x1g) * (y2g - y1g)
    area_u = area1 + area2 - area_i
    
    return area_i / area_u

class CameraThread(threading.Thread):
    def __init__(self, camera):
        super().__init__(daemon=True)
        self.camera = camera
        self.running = True
        self.cap = None
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self.last_monitor_time = time.time()
        self._prev_detections = {}
        self._track_id_counter = {}
        self._track_timeout = 3.0
        self._last_seen = {}

    def run(self):
        logger.info(f"摄像头[{self.camera.id}] {self.camera.name} 视频理解线程启动")

        capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        capture_thread.start()

        while self.running:
            if time.time() - self.last_monitor_time > MONITOR_INTERVAL:
                self._monitor_resources()
                self.last_monitor_time = time.time()

            triggered = self._frame_event.wait(timeout=1.0)
            if not triggered:
                continue
            self._frame_event.clear()

            with self._frame_lock:
                frame = self._latest_frame
            if frame is None:
                continue

            try:
                result = analyze_frame(self.camera.id, frame)
                
                person_count = result.get('person_count', 0)
                vehicle_count = result.get('vehicle_count', 0)
                event_result = result.get('event')
                trigger_alert = result.get('trigger_alert', False)
                resolve_alert = result.get('resolve_alert', False)
                objects = result.get('objects', [])

                annotated = frame.copy()

                event_label = "Normal"
                if event_result:
                    event_label = event_result.get('event_type', 'normal_activity').replace('_', ' ').title()
                    confidence = event_result.get('confidence', 0)

                cv2.putText(annotated, f"Person: {person_count}  Car: {vehicle_count}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated, f"Event: {event_label}",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                if person_count > 0 or vehicle_count > 0:
                    cv2.circle(annotated, (annotated.shape[1] - 30, 30), 15, (0, 0, 255), -1)
                    cv2.putText(annotated, "!", (annotated.shape[1] - 36, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                with annotated_frames_lock:
                    annotated_frames[self.camera.id] = annotated

                with detection_stats_lock:
                    detection_stats[self.camera.id] = {
                        "person_count": person_count,
                        "car_count": vehicle_count,
                    }

                detections = []
                current_time = time.time()
                
                active_tracks = set()
                
                for obj in objects:
                    bbox = obj.get('bbox', [0, 0, 0, 0])
                    class_name = obj['class']
                    
                    matched_track_id = None
                    max_iou = 0.05
                    
                    for track_id, prev_info in list(self._prev_detections.items()):
                        if prev_info['class_name'] != class_name:
                            continue
                        if current_time - self._last_seen.get(track_id, 0) > 10.0:
                            continue
                        
                        iou_score = _iou(bbox, prev_info['bbox'])
                        if iou_score > max_iou:
                            max_iou = iou_score
                            matched_track_id = track_id
                    
                    if matched_track_id is not None:
                        track_id = matched_track_id
                    else:
                        track_id = _get_next_track_id()
                    
                    detections.append({
                        "track_id": track_id,
                        "class_name": class_name,
                        "bbox": bbox,
                        "confidence": obj.get('score', 0)
                    })
                    
                    self._prev_detections[track_id] = {
                        'class_name': class_name,
                        'bbox': bbox
                    }
                    self._last_seen[track_id] = current_time
                    active_tracks.add(track_id)
                
                stale_tracks = [tid for tid in self._prev_detections if tid not in active_tracks]
                for tid in stale_tracks:
                    self._prev_detections.pop(tid, None)
                    self._last_seen.pop(tid, None)

                queue_item = {
                    "camera_id": self.camera.id,
                    "detections": detections,
                }

                if trigger_alert and event_result:
                    logger.info(f"摄像头[{self.camera.id}] 触发告警: {event_label}")
                    queue_item["video_event"] = {
                        "event_type": event_result['event_type'],
                        "confidence": event_result['confidence'],
                        "probabilities": event_result.get('probabilities', {})
                    }
                    queue_item["action"] = "trigger"

                if resolve_alert:
                    logger.info(f"摄像头[{self.camera.id}] 解除告警")
                    queue_item["action"] = "resolve"

                try:
                    detection_queue.put(queue_item, block=False, timeout=0.1)
                except queue.Full:
                    logger.warning(f"摄像头[{self.camera.id}] 事件队列已满")

            except Exception as e:
                logger.error(f"摄像头[{self.camera.id}] 推理异常: {e}")

        if self.cap is not None:
            self.cap.release()
        with latest_frames_lock:
            latest_frames.pop(self.camera.id, None)
        with annotated_frames_lock:
            annotated_frames.pop(self.camera.id, None)
        with detection_stats_lock:
            detection_stats.pop(self.camera.id, None)
        logger.info(f"摄像头[{self.camera.id}] 视频理解线程已停止")

    def _monitor_resources(self):
        try:
            memory = psutil.virtual_memory()
            cpu = psutil.cpu_percent(interval=1)
            logger.info(f"系统资源 - 内存: {memory.percent:.1f}%, CPU: {cpu:.1f}%")
        except Exception as e:
            logger.error(f"资源监控异常: {e}")

    def _capture_loop(self):
        while self.running:
            try:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.camera.rtsp_url, cv2.CAP_FFMPEG)
                    if not self.cap.isOpened():
                        logger.warning(f"摄像头[{self.camera.id}] 连接失败，1秒后重试")
                        time.sleep(1)
                        continue
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    logger.info(f"摄像头[{self.camera.id}] 已连接")

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    logger.warning(f"摄像头[{self.camera.id}] 读取帧失败，重连中")
                    self.cap.release()
                    self.cap = None
                    time.sleep(1)
                    continue

                frame_resized = cv2.resize(frame, (self.camera.inference_width, self.camera.inference_height))

                with self._frame_lock:
                    self._latest_frame = frame_resized

                with latest_frames_lock:
                    latest_frames[self.camera.id] = frame_resized

                self._frame_event.set()

            except Exception as e:
                logger.error(f"摄像头[{self.camera.id}] 采集异常: {e}")
                time.sleep(0.5)

    def stop(self):
        self.running = False
        self._frame_event.set()

def start_camera_thread(camera, db=None):
    if camera.id in camera_threads and camera_threads[camera.id].is_alive():
        stop_camera_thread(camera.id)
    t = CameraThread(camera)
    camera_threads[camera.id] = t
    t.start()

def stop_camera_thread(camera_id: int):
    t = camera_threads.pop(camera_id, None)
    if t is not None:
        t.stop()