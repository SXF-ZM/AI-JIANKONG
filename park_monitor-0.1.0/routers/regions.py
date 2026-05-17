import json
import threading

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel

from database import get_db
from models import MonitorRegion
from services.alert_engine import config_reload_event

router = APIRouter(prefix="/api/regions", tags=["regions"])


class RegionCreate(BaseModel):
    camera_id: int
    name: str
    region_type: str
    points: list
    threshold_seconds: int = 600
    enabled: bool = True


class RegionUpdate(BaseModel):
    name: str | None = None
    region_type: str | None = None
    points: list | None = None
    threshold_seconds: int | None = None
    enabled: bool | None = None


@router.get("")
def get_regions(camera_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(MonitorRegion)
    if camera_id is not None:
        query = query.filter(MonitorRegion.camera_id == camera_id)
    regions = query.all()
    result = []
    for r in regions:
        item = {
            "id": r.id,
            "camera_id": r.camera_id,
            "name": r.name,
            "region_type": r.region_type,
            "points": json.loads(r.points),
            "threshold_seconds": r.threshold_seconds,
            "enabled": r.enabled,
        }
        result.append(item)
    return result


@router.get("/{region_id}")
def get_region(region_id: int, db: Session = Depends(get_db)):
    region = db.query(MonitorRegion).filter(MonitorRegion.id == region_id).first()
    if not region:
        raise HTTPException(status_code=404, detail="区域不存在")
    return {
        "id": region.id,
        "camera_id": region.camera_id,
        "name": region.name,
        "region_type": region.region_type,
        "points": json.loads(region.points),
        "threshold_seconds": region.threshold_seconds,
        "enabled": region.enabled,
    }


@router.post("")
def create_region(data: RegionCreate, db: Session = Depends(get_db)):
    region = MonitorRegion(
        camera_id=data.camera_id,
        name=data.name,
        region_type=data.region_type,
        points=json.dumps(data.points),
        threshold_seconds=data.threshold_seconds,
        enabled=data.enabled,
    )
    db.add(region)
    db.commit()
    db.refresh(region)
    config_reload_event.set()
    return {
        "id": region.id,
        "camera_id": region.camera_id,
        "name": region.name,
        "region_type": region.region_type,
        "points": json.loads(region.points),
        "threshold_seconds": region.threshold_seconds,
        "enabled": region.enabled,
    }


@router.put("/{region_id}")
def update_region(region_id: int, data: RegionUpdate, db: Session = Depends(get_db)):
    region = db.query(MonitorRegion).filter(MonitorRegion.id == region_id).first()
    if not region:
        raise HTTPException(status_code=404, detail="区域不存在")
    update_data = data.model_dump(exclude_unset=True)
    if "points" in update_data:
        update_data["points"] = json.dumps(update_data["points"])
    for key, value in update_data.items():
        setattr(region, key, value)
    db.commit()
    db.refresh(region)
    config_reload_event.set()
    return {
        "id": region.id,
        "camera_id": region.camera_id,
        "name": region.name,
        "region_type": region.region_type,
        "points": json.loads(region.points),
        "threshold_seconds": region.threshold_seconds,
        "enabled": region.enabled,
    }


@router.delete("/{region_id}")
def delete_region(region_id: int, db: Session = Depends(get_db)):
    region = db.query(MonitorRegion).filter(MonitorRegion.id == region_id).first()
    if not region:
        raise HTTPException(status_code=404, detail="区域不存在")
    db.delete(region)
    db.commit()
    config_reload_event.set()
    return {"detail": "已删除"}
