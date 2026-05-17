import json
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
from shapely.geometry import Polygon, box, Point, LineString

from database import SessionLocal
from models import Alert, Camera, LoiteringState, FireLaneState, MonitorRegion
from services.ws_manager import alert_ws_manager

logger = logging.getLogger(__name__)

detection_queue = queue.Queue(maxsize=200)
config_reload_event = threading.Event()

fence_state: dict[tuple, str] = {}
fence_last_seen: dict[tuple, datetime] = {}

regions_cache: dict[int, list] = {}

active_alerts: dict[tuple, int] = {}

_main_loop = None

alert_executor = ThreadPoolExecutor(max_workers=8)


def set_main_loop(loop):
    global _main_loop
    _main_loop = loop


def _load_regions():
    db = SessionLocal()
    try:
        regions = db.query(MonitorRegion).filter(MonitorRegion.enabled == True).all()
        cache = {}
        for r in regions:
            item = {
                "id": r.id,
                "camera_id": r.camera_id,
                "name": r.name,
                "region_type": r.region_type,
                "points": json.loads(r.points),
                "threshold_seconds": r.threshold_seconds or 10,
            }
            if r.camera_id not in cache:
                cache[r.camera_id] = []
            cache[r.camera_id].append(item)
        return cache
    finally:
        db.close()


def _trigger_alert(camera_id, alert_info, db):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        return

    key = (camera_id, alert_info["alert_type"], alert_info.get("region_id", 0), alert_info.get("track_id", 0))
    if key in active_alerts:
        return

    alert = Alert(
        camera_id=camera_id,
        alert_type=alert_info["alert_type"],
        track_id=alert_info.get("track_id", 0),
        class_name=alert_info["class_name"],
        description=alert_info["description"],
        resolved=False,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)

    active_alerts[key] = alert.id

    _save_snapshot.delay(camera_id, alert.id)

    import asyncio
    msg = {
        "event": "new_alert",
        "alert_id": alert.id,
        "camera_id": camera_id,
        "camera_name": camera.name,
        "alert_type": alert.alert_type,
        "class_name": alert.class_name,
        "description": alert.description,
        "timestamp": alert.triggered_at.isoformat(),
    }
    if _main_loop is not None:
        asyncio.run_coroutine_threadsafe(
            alert_ws_manager.broadcast(msg),
            _main_loop,
        )

    logger.info(f"告警触发: {alert.description}")


def _save_snapshot(camera_id, alert_id):
    try:
        from services.camera_thread import latest_frames
        frame = latest_frames.get(camera_id)
        if frame is not None:
            snapshot_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "snapshots")
            os.makedirs(snapshot_dir, exist_ok=True)
            filename = f"alert_{alert_id}_{int(time.time())}.jpg"
            filepath = os.path.join(snapshot_dir, filename)
            cv2.imwrite(filepath, frame)
            db = SessionLocal()
            try:
                alert = db.query(Alert).filter(Alert.id == alert_id).first()
                if alert:
                    alert.snapshot_path = f"/static/snapshots/{filename}"
                    db.commit()
            finally:
                db.close()
    except Exception as e:
        logger.error(f"保存快照失败: {e}")


_save_snapshot.delay = _save_snapshot


def _check_fire_lane(region, detections, camera_id, db):
    alerts = []
    resolved_keys = []
    points = region["points"]
    threshold = region["threshold_seconds"]
    polygon = Polygon(points)

    active_track_ids = set()

    for det in detections:
        track_id = det["track_id"]
        class_name = det["class_name"]
        bbox = det["bbox"]
        x1, y1, x2, y2 = bbox
        bbox_rect = box(x1, y1, x2, y2)

        intersection = polygon.intersection(bbox_rect)
        overlap_ratio = intersection.area / bbox_rect.area if bbox_rect.area > 0 else 0
        if overlap_ratio > 0.3:
            active_track_ids.add(track_id)
            logger.debug(f"消防通道检测: camera={camera_id}, track={track_id}, class={class_name}, overlap={overlap_ratio:.2f}")

            state = db.query(FireLaneState).filter(
                FireLaneState.camera_id == camera_id,
                FireLaneState.region_id == region["id"],
                FireLaneState.track_id == track_id,
            ).first()

            now = datetime.now()
            if not state:
                state = FireLaneState(
                    camera_id=camera_id,
                    region_id=region["id"],
                    track_id=track_id,
                    class_name=class_name,
                    first_seen=now,
                    last_seen=now,
                    alerted=False,
                )
                db.add(state)
            else:
                state.last_seen = now

            db.commit()

            if not state.alerted:
                elapsed = (now - state.first_seen).total_seconds()
                if elapsed > threshold:
                    state.alerted = True
                    db.commit()
                    alerts.append({
                        "alert_type": "fire_lane_occupied",
                        "region_id": region["id"],
                        "track_id": track_id,
                        "class_name": class_name,
                        "description": f"消防通道占用检测: {class_name} 在 {region['name']} 区域滞留超过 {threshold} 秒",
                    })

    states = db.query(FireLaneState).filter(
        FireLaneState.camera_id == camera_id,
        FireLaneState.region_id == region["id"],
    ).all()

    for state in states:
        if state.track_id not in active_track_ids:
            resolved_keys.append((camera_id, "fire_lane_occupied", region["id"], state.track_id))
            db.delete(state)
    db.commit()

    return alerts, resolved_keys


def _check_fence(region, detections, camera_id):
    alerts = []
    points = region["points"]
    if len(points) < 2:
        return alerts

    line = LineString(points)

    for det in detections:
        track_id = det["track_id"]
        class_name = det["class_name"]

        if class_name != "person":
            continue

        bbox = det["bbox"]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2

        p = Point(cx, cy)
        distance = line.distance(p)

        if distance < 50:
            ab = line.coords[1]
            ap = (cx, cy)
            abx = ab[0] - line.coords[0][0]
            aby = ab[1] - line.coords[0][1]
            apx = ap[0] - line.coords[0][0]
            apy = ap[1] - line.coords[0][1]
            cross = abx * apy - aby * apx

            if cross > 0:
                current_side = "positive"
            elif cross < 0:
                current_side = "negative"
            else:
                continue

            key = (camera_id, track_id)
            last_side = fence_state.get(key)

            if last_side is not None and last_side != current_side:
                alerts.append({
                    "alert_type": "fence_climbing",
                    "region_id": region["id"],
                    "track_id": track_id,
                    "class_name": class_name,
                    "description": f"围栏翻越检测: {class_name} 穿越 {region['name']} 围栏",
                })

            fence_state[key] = current_side
            fence_last_seen[key] = datetime.now()

    return alerts


def _check_loitering(region, detections, camera_id, db):
    alerts = []
    resolved_keys = []
    points = region["points"]
    threshold = region["threshold_seconds"]
    polygon = Polygon(points)

    active_track_ids = set()

    for det in detections:
        track_id = det["track_id"]
        class_name = det["class_name"]
        bbox = det["bbox"]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2

        if polygon.contains(Point(cx, cy)):
            active_track_ids.add(track_id)

            state = db.query(LoiteringState).filter(
                LoiteringState.camera_id == camera_id,
                LoiteringState.region_id == region["id"],
                LoiteringState.track_id == track_id,
            ).first()

            now = datetime.now()
            if not state:
                state = LoiteringState(
                    camera_id=camera_id,
                    region_id=region["id"],
                    track_id=track_id,
                    class_name=class_name,
                    first_seen=now,
                    last_seen=now,
                    alerted=False,
                )
                db.add(state)
            else:
                state.last_seen = now

            db.commit()

            if not state.alerted:
                elapsed = (now - state.first_seen).total_seconds()
                if elapsed > threshold:
                    state.alerted = True
                    db.commit()
                    alert_type = "person_loitering" if class_name == "person" else "vehicle_loitering"
                    alerts.append({
                        "alert_type": alert_type,
                        "region_id": region["id"],
                        "track_id": track_id,
                        "class_name": class_name,
                        "description": f"滞留检测: {class_name} 在 {region['name']} 区域滞留超过 {threshold} 秒",
                    })

    states = db.query(LoiteringState).filter(
        LoiteringState.camera_id == camera_id,
        LoiteringState.region_id == region["id"],
    ).all()

    for state in states:
        if state.track_id not in active_track_ids:
            resolved_keys.append((camera_id, "person_loitering", region["id"], state.track_id))
            resolved_keys.append((camera_id, "vehicle_loitering", region["id"], state.track_id))
            db.delete(state)
    db.commit()

    return alerts, resolved_keys


def _cleanup_states(db):
    from datetime import timedelta
    now = datetime.now()
    cutoff = now - timedelta(seconds=30)
    stale = db.query(LoiteringState).filter(
        LoiteringState.last_seen < cutoff
    ).all()
    for s in stale:
        db.delete(s)
    stale_fl = db.query(FireLaneState).filter(
        FireLaneState.last_seen < cutoff
    ).all()
    for s in stale_fl:
        db.delete(s)
    db.commit()

    stale_keys = [k for k, v in fence_last_seen.items() if (now - v).total_seconds() > 30]
    for k in stale_keys:
        fence_state.pop(k, None)
        fence_last_seen.pop(k, None)


def _cleanup_old_snapshots():
    try:
        snapshot_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "snapshots")
        if not os.path.exists(snapshot_dir):
            return

        max_age_seconds = 7 * 24 * 60 * 60
        current_time = time.time()

        for filename in os.listdir(snapshot_dir):
            filepath = os.path.join(snapshot_dir, filename)
            if os.path.isfile(filepath):
                if current_time - os.path.getmtime(filepath) > max_age_seconds:
                    os.remove(filepath)
                    logger.info(f"已清理过期快照: {filename}")
    except Exception as e:
        logger.error(f"清理快照失败: {e}")


def _process_video_event(camera_id, video_event, db):
    event_type = video_event["event_type"]
    confidence = video_event["confidence"]

    event_descriptions = {
        "person_loitering": "人员滞留检测",
        "vehicle_loitering": "车辆滞留检测",
        "fire_lane_occupied": "消防通道占用",
        "fence_climbing": "翻越围栏检测",
    }

    if event_type not in event_descriptions:
        return

    event_type_to_region_type = {
        "person_loitering": "loitering_area",
        "vehicle_loitering": "loitering_area",
        "fire_lane_occupied": "fire_lane",
        "fence_climbing": "fence",
    }
    
    region_type = event_type_to_region_type.get(event_type)
    if region_type:
        camera_regions = regions_cache.get(camera_id, [])
        has_matching_region = any(r["region_type"] == region_type for r in camera_regions)
        if not has_matching_region:
            logger.debug(f"摄像头[{camera_id}]未配置{region_type}区域，跳过视频理解告警: {event_type}")
            return

    key = (camera_id, event_type, 0, 0)
    if key in active_alerts:
        return

    description = f"视频理解检测: {event_descriptions[event_type]} (置信度: {confidence:.2f})"
    alert_info = {
        "alert_type": event_type,
        "region_id": 0,
        "track_id": 0,
        "class_name": event_type.replace("_", " "),
        "description": description,
    }
    _trigger_alert(camera_id, alert_info, db)
    logger.info(f"视频理解事件触发告警: {description}")


def _resolve_camera_alerts(camera_id):
    db = SessionLocal()
    try:
        unresolved_alerts = db.query(Alert).filter(
            Alert.camera_id == camera_id,
            Alert.resolved == False
        ).all()
        
        for alert in unresolved_alerts:
            if alert.alert_type == "fence_climbing":
                continue
            
            alert.resolved = True
            db.commit()
            
            key = (camera_id, alert.alert_type, alert.region_id or 0, alert.track_id or 0)
            active_alerts.pop(key, None)
            
            logger.info(f"告警已解除: {alert.description}")
            
            import asyncio
            msg = {
                "event": "alert_resolved",
                "alert_id": alert.id,
                "camera_id": camera_id,
            }
            if _main_loop is not None:
                asyncio.run_coroutine_threadsafe(
                    alert_ws_manager.broadcast(msg),
                    _main_loop,
                )
    finally:
        db.close()


def _process_detection_item(item):
    try:
        camera_id = item["camera_id"]
        
        action = item.get("action")
        if action == "resolve":
            _resolve_camera_alerts(camera_id)

        db = SessionLocal()
        try:
            if "video_event" in item and item["video_event"]:
                _process_video_event(camera_id, item["video_event"], db)

            if "detections" not in item:
                return

            detections = item["detections"]
            camera_regions = regions_cache.get(camera_id, [])

            if not camera_regions:
                return

            all_alerts = []
            all_resolved_keys = []
            for region in camera_regions:
                if region["region_type"] == "fire_lane":
                    new_alerts, resolved_keys = _check_fire_lane(region, detections, camera_id, db)
                    all_alerts.extend(new_alerts)
                    all_resolved_keys.extend(resolved_keys)
                elif region["region_type"] == "fence":
                    new_alerts = _check_fence(region, detections, camera_id)
                    all_alerts.extend(new_alerts)
                elif region["region_type"] == "loitering_area":
                    new_alerts, resolved_keys = _check_loitering(region, detections, camera_id, db)
                    all_alerts.extend(new_alerts)
                    all_resolved_keys.extend(resolved_keys)

            for alert_info in all_alerts:
                _trigger_alert(camera_id, alert_info, db)

            for key in all_resolved_keys:
                alert_id = active_alerts.pop(key, None)
                if alert_id is not None:
                    alert_obj = db.query(Alert).filter(Alert.id == alert_id).first()
                    if alert_obj and not alert_obj.resolved:
                        alert_obj.resolved = True
                        db.commit()
                        import asyncio
                        msg = {
                            "event": "alert_resolved",
                            "alert_id": alert_obj.id,
                            "camera_id": camera_id,
                        }
                        if _main_loop is not None:
                            asyncio.run_coroutine_threadsafe(
                                alert_ws_manager.broadcast(msg),
                                _main_loop,
                            )
                        logger.info(f"告警解除: {alert_obj.description}")
        finally:
            db.close()
    except Exception as e:
        logger.error(f"处理检测结果异常: {e}")


class AlertEngineThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.running = True
        self.last_cleanup = time.time()
        self.last_snapshot_cleanup = time.time()

    def run(self):
        global regions_cache
        logger.info("告警引擎线程启动")
        regions_cache = _load_regions()

        while self.running:
            try:
                if config_reload_event.is_set():
                    config_reload_event.clear()
                    regions_cache = _load_regions()
                    logger.info("区域配置已重新加载")

                batch = []
                while not detection_queue.empty() and len(batch) < 10:
                    try:
                        item = detection_queue.get(block=False)
                        batch.append(item)
                        detection_queue.task_done()
                    except queue.Empty:
                        break

                if batch:
                    for item in batch:
                        alert_executor.submit(_process_detection_item, item)
                else:
                    try:
                        item = detection_queue.get(timeout=1)
                        alert_executor.submit(_process_detection_item, item)
                        detection_queue.task_done()
                    except Exception:
                        pass

                now = time.time()
                if now - self.last_cleanup > 60:
                    db = SessionLocal()
                    try:
                        _cleanup_states(db)
                    finally:
                        db.close()
                    self.last_cleanup = now

                if now - self.last_snapshot_cleanup > 3600:
                    _cleanup_old_snapshots()
                    self.last_snapshot_cleanup = now

            except Exception as e:
                logger.error(f"告警引擎异常: {e}")
                time.sleep(1)

    def stop(self):
        self.running = False