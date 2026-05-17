from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, Text
from sqlalchemy.orm import relationship

from database import Base


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(Text, nullable=False)
    rtsp_url = Column(Text, nullable=False)
    enabled = Column(Boolean, default=True)
    inference_width = Column(Integer, default=640)
    inference_height = Column(Integer, default=480)

    regions = relationship("MonitorRegion", back_populates="camera", cascade="all, delete-orphan")
    alerts = relationship("Alert", back_populates="camera")


class MonitorRegion(Base):
    __tablename__ = "monitor_regions"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False)
    name = Column(Text, nullable=False)
    region_type = Column(Text, nullable=False)
    points = Column(Text, nullable=False)
    threshold_seconds = Column(Integer, default=600)
    enabled = Column(Boolean, default=True)

    camera = relationship("Camera", back_populates="regions")


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False)
    alert_type = Column(Text, nullable=False)
    region_id = Column(Integer, ForeignKey("monitor_regions.id"), nullable=True)
    track_id = Column(Integer, nullable=True)
    class_name = Column(Text, nullable=True)
    snapshot_path = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    triggered_at = Column(DateTime, default=datetime.now)
    resolved = Column(Boolean, default=False)

    camera = relationship("Camera", back_populates="alerts")


class LoiteringState(Base):
    __tablename__ = "loitering_state"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, nullable=False)
    track_id = Column(Integer, nullable=False)
    class_name = Column(Text, nullable=False)
    region_id = Column(Integer, nullable=False)
    first_seen = Column(DateTime, default=datetime.now)
    last_seen = Column(DateTime, default=datetime.now)
    alerted = Column(Boolean, default=False)


class FireLaneState(Base):
    __tablename__ = "fire_lane_state"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, nullable=False)
    track_id = Column(Integer, nullable=False)
    class_name = Column(Text, nullable=False)
    region_id = Column(Integer, nullable=False)
    first_seen = Column(DateTime, default=datetime.now)
    last_seen = Column(DateTime, default=datetime.now)
    alerted = Column(Boolean, default=False)
