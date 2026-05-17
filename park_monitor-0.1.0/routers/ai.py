from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from pydantic import BaseModel
import psutil
import os
import requests
import json
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

from database import get_db
from models import Camera, Alert

# 大模型API配置
MODEL_API_KEY = os.getenv("MODEL_API_KEY", "your-api-key-here")
MODEL_API_URL = os.getenv("MODEL_API_URL", "https://api.openai.com/v1/chat/completions")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")

router = APIRouter(prefix="/api", tags=["ai"])


class AIQuery(BaseModel):
    query: str


class AIResponse(BaseModel):
    response: str


def call_llm_api(query: str, system_info: dict) -> str:
    """调用大模型API"""
    try:
        # 构建系统提示
        system_prompt = f"你是园区智能视频监控系统的AI助手，负责回答用户的问题和提供操作建议。\n"
        system_prompt += f"系统状态：\n"
        system_prompt += f"- 服务器状态：{system_info.get('server_status', '运行中')}\n"
        system_prompt += f"- 摄像头数量：{system_info.get('camera_count', 0)}\n"
        system_prompt += f"- 启用的摄像头：{system_info.get('enabled_cameras', 0)}\n"
        system_prompt += f"- 未解决的告警：{system_info.get('alert_count', 0)}\n"
        system_prompt += f"- 系统负载：{system_info.get('system_load', 0)}%\n"
        system_prompt += "请根据以上信息回答用户的问题，保持回答简洁明了。"
        
        # 构建请求数据
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            "temperature": 0.7
        }
        
        # 发送请求
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {MODEL_API_KEY}"
        }
        
        response = requests.post(MODEL_API_URL, headers=headers, data=json.dumps(payload), timeout=10)
        response.raise_for_status()
        
        # 解析响应
        result = response.json()
        return result['choices'][0]['message']['content']
    except Exception as e:
        print(f"调用大模型API失败: {e}")
        return "抱歉，AI服务暂时不可用。"


@router.post("/ai/query", response_model=AIResponse)
async def ai_query(data: AIQuery, db: Session = Depends(get_db)):
    """处理AI助手查询"""
    query = data.query.lower()
    
    # 获取系统状态信息
    cpu_usage = psutil.cpu_percent(interval=1)
    camera_count = db.query(Camera).count()
    enabled_cameras = db.query(Camera).filter(Camera.enabled == True).count()
    alert_count = db.query(Alert).filter(Alert.resolved == False).count()
    
    system_info = {
        "server_status": "运行中",
        "camera_count": camera_count,
        "enabled_cameras": enabled_cameras,
        "alert_count": alert_count,
        "system_load": round(cpu_usage, 2)
    }
    
    # 简单的规则匹配（快速响应常见问题）
    if any(keyword in query for keyword in ["你好", "您好", "hi", "hello"]):
        response = "您好！我是园区智能视频监控系统的AI助手，有什么可以帮助您的？"
    elif any(keyword in query for keyword in ["系统状态", "运行状态"]):
        response = f"系统运行正常，CPU负载{system_info['system_load']}%，共有{system_info['camera_count']}个摄像头，其中{system_info['enabled_cameras']}个正在运行。"
    elif any(keyword in query for keyword in ["摄像头", "监控"]):
        response = f"系统共有{system_info['camera_count']}个摄像头，其中{system_info['enabled_cameras']}个正在运行。"
    elif any(keyword in query for keyword in ["告警", "警报"]):
        response = f"当前有{system_info['alert_count']}个未解决的告警。"
    elif any(keyword in query for keyword in ["帮助", "命令"]):
        response = "可用命令包括：查看摄像头、开启或关闭摄像头、查看告警、查询系统状态。"
    else:
        # 调用大模型处理复杂问题
        response = call_llm_api(data.query, system_info)
    
    return AIResponse(response=response)


@router.get("/system/status")
async def get_system_status(db: Session = Depends(get_db)):
    """获取系统运行状态"""
    # 系统信息
    cpu_usage = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    memory_usage = memory.percent
    
    # 应用信息
    camera_count = db.query(Camera).count()
    enabled_cameras = db.query(Camera).filter(Camera.enabled == True).count()
    alert_count = db.query(Alert).filter(Alert.resolved == False).count()
    
    return {
        "server_status": "运行中",
        "camera_count": camera_count,
        "enabled_cameras": enabled_cameras,
        "alert_count": alert_count,
        "system_load": round(cpu_usage, 2),
        "memory_usage": round(memory_usage, 2)
    }
