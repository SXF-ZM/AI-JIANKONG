from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel

from database import get_db
from models import Camera
from services.camera_thread import camera_threads, start_camera_thread, stop_camera_thread

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


class CameraCreate(BaseModel):
    name: str
    rtsp_url: str
    inference_width: int = 640
    inference_height: int = 480
    enabled: bool = True


class CameraUpdate(BaseModel):
    name: str | None = None
    rtsp_url: str | None = None
    inference_width: int | None = None
    inference_height: int | None = None
    enabled: bool | None = None


@router.get("")
def get_cameras(db: Session = Depends(get_db)):
    return db.query(Camera).all()


@router.get("/{camera_id}")
def get_camera(camera_id: int, db: Session = Depends(get_db)):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="摄像头不存在")
    return camera


@router.post("")
def create_camera(data: CameraCreate, db: Session = Depends(get_db)):
    camera = Camera(**data.model_dump())
    db.add(camera)
    db.commit()
    db.refresh(camera)
    if camera.enabled:
        start_camera_thread(camera, db)
    return camera


@router.put("/{camera_id}")
def update_camera(camera_id: int, data: CameraUpdate, db: Session = Depends(get_db)):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="摄像头不存在")
    was_enabled = camera.enabled
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(camera, key, value)
    db.commit()
    db.refresh(camera)
    if was_enabled and not camera.enabled:
        stop_camera_thread(camera_id)
    elif not was_enabled and camera.enabled:
        start_camera_thread(camera, db)
    elif camera.enabled:
        stop_camera_thread(camera_id)
        start_camera_thread(camera, db)
    return camera


@router.delete("/{camera_id}")
def delete_camera(camera_id: int, db: Session = Depends(get_db)):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="摄像头不存在")
    stop_camera_thread(camera_id)
    db.delete(camera)
    db.commit()
    return {"detail": "已删除"}


@router.post("/{camera_id}/toggle")
def toggle_camera(camera_id: int, db: Session = Depends(get_db)):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="摄像头不存在")
    camera.enabled = not camera.enabled
    db.commit()
    db.refresh(camera)
    if camera.enabled:
        start_camera_thread(camera, db)
    else:
        stop_camera_thread(camera_id)
    return camera


@router.post("/{camera_id}/enable")
def enable_camera(camera_id: int, db: Session = Depends(get_db)):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="摄像头不存在")
    if not camera.enabled:
        camera.enabled = True
        db.commit()
        db.refresh(camera)
        start_camera_thread(camera, db)
    return {"success": True, "message": "摄像头已开启"}


@router.post("/{camera_id}/disable")
def disable_camera(camera_id: int, db: Session = Depends(get_db)):
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="摄像头不存在")
    if camera.enabled:
        camera.enabled = False
        db.commit()
        db.refresh(camera)
        stop_camera_thread(camera_id)
    return {"success": True, "message": "摄像头已关闭"}
