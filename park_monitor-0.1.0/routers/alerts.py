from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import and_

from database import get_db
from models import Alert, LoiteringState, FireLaneState

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


def serialize_alert(alert):
    return {
        "id": alert.id,
        "camera_id": alert.camera_id,
        "alert_type": alert.alert_type,
        "region_id": alert.region_id,
        "track_id": alert.track_id,
        "class_name": alert.class_name,
        "snapshot_path": alert.snapshot_path,
        "description": alert.description,
        "triggered_at": alert.triggered_at.isoformat() if alert.triggered_at else None,
        "resolved": alert.resolved,
    }


@router.get("")
def get_alerts(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    camera_id: int | None = None,
    alert_type: str | None = None,
    resolved: bool | None = None,
    db: Session = Depends(get_db),
):
    query = db.query(Alert)
    if camera_id is not None:
        query = query.filter(Alert.camera_id == camera_id)
    if alert_type:
        query = query.filter(Alert.alert_type == alert_type)
    if resolved is not None:
        query = query.filter(Alert.resolved == resolved)
    total = query.count()
    items = query.order_by(Alert.triggered_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return {"total": total, "page": page, "page_size": page_size, "items": [serialize_alert(a) for a in items]}


@router.get("/unresolved/count")
def get_unresolved_count(db: Session = Depends(get_db)):
    count = db.query(Alert).filter(Alert.resolved == False).count()
    return {"count": count}


@router.get("/{alert_id}")
def get_alert(alert_id: int, db: Session = Depends(get_db)):
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="告警不存在")
    return alert


@router.put("/{alert_id}/resolve")
def resolve_alert(alert_id: int, db: Session = Depends(get_db)):
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="告警不存在")
    alert.resolved = True
    db.commit()
    db.refresh(alert)
    return alert


@router.delete("/clear_all")
def clear_all_alerts(db: Session = Depends(get_db)):
    db.query(Alert).delete()
    db.query(LoiteringState).delete()
    db.query(FireLaneState).delete()
    db.commit()

    from services.alert_engine import active_alerts, fence_state, fence_last_seen
    active_alerts.clear()
    fence_state.clear()
    fence_last_seen.clear()

    import os
    snapshot_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "snapshots")
    if os.path.isdir(snapshot_dir):
        for f in os.listdir(snapshot_dir):
            if f.endswith('.jpg'):
                os.remove(os.path.join(snapshot_dir, f))

    return {"detail": "已清空所有告警历史并重置检测状态"}
