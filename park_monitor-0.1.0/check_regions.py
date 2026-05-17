from database import SessionLocal
from models import MonitorRegion

# 连接数据库
db = SessionLocal()

try:
    # 查询所有区域配置
    regions = db.query(MonitorRegion).all()
    
    print('=== 现有区域配置 ===')
    if regions:
        for r in regions:
            print(f'ID: {r.id}')
            print(f'  摄像头ID: {r.camera_id}')
            print(f'  区域类型: {r.region_type}')
            print(f'  区域名称: {r.name}')
            print(f'  启用状态: {r.enabled}')
            print(f'  阈值(秒): {r.threshold_seconds}')
            print(f'  坐标点: {r.points}')
            print('---')
    else:
        print('没有找到区域配置')
        
    # 检查摄像头配置
    from models import Camera
    cameras = db.query(Camera).all()
    print('\n=== 摄像头配置 ===')
    for cam in cameras:
        print(f'ID: {cam.id}, 名称: {cam.name}, 启用: {cam.enabled}')
        
finally:
    db.close()