import json
import time
from datetime import datetime

from database import SessionLocal
from models import MonitorRegion, FireLaneState, Camera

# 连接数据库
db = SessionLocal()

try:
    # 获取摄像头1的区域配置
    regions = db.query(MonitorRegion).filter(MonitorRegion.camera_id == 1).all()
    print('=== 摄像头1的区域配置 ===')
    for region in regions:
        print(f'区域ID: {region.id}')
        print(f'区域类型: {region.region_type}')
        print(f'区域名称: {region.name}')
        print(f'阈值(秒): {region.threshold_seconds}')
        print(f'坐标点: {region.points}')
        print('---')
    
    # 检查FireLaneState
    print('\n=== FireLaneState 状态 ===')
    states = db.query(FireLaneState).filter(FireLaneState.camera_id == 1).all()
    if states:
        for state in states:
            print(f'ID: {state.id}')
            print(f'  摄像头ID: {state.camera_id}')
            print(f'  跟踪ID: {state.track_id}')
            print(f'  类别: {state.class_name}')
            print(f'  区域ID: {state.region_id}')
            print(f'  首次看到: {state.first_seen}')
            print(f'  最后看到: {state.last_seen}')
            print(f'  已告警: {state.alerted}')
            print(f'  持续时间: {(datetime.now() - state.first_seen).total_seconds():.2f}秒')
            print('---')
    else:
        print('没有FireLaneState记录')
    
    # 检查是否有告警
    from models import Alert
    print('\n=== 最近告警 ===')
    alerts = db.query(Alert).filter(Alert.camera_id == 1).order_by(Alert.triggered_at.desc()).limit(5).all()
    for alert in alerts:
        print(f'ID: {alert.id}')
        print(f'  类型: {alert.alert_type}')
        print(f'  描述: {alert.description}')
        print(f'  触发时间: {alert.triggered_at}')
        print(f'  已解决: {alert.resolved}')
        print('---')
    
finally:
    db.close()

print('\n=== 测试完成 ===')