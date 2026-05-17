# 园区智能视频监控监测系统

基于视频理解模型（R3D-18 + FasterRCNN）+ FastAPI 的实时视频监控智能分析系统，支持多路 RTSP 摄像头接入，自动识别消防通道占用、车辆/人员滞留、翻越围栏等违规行为并实时告警。

## 功能特性

- **实时视频监控** — 多路 RTSP 流同时接入，Web 端实时查看标注后的视频画面
- **智能检测** — 基于 YOLOv8 目标检测 + ByteTrack 多目标跟踪
- **四种违规检测**：
  - 消防通道占用（多边形区域，持续占用超阈值告警）
  - 车辆滞留（多边形区域，停留超阈值告警）
  - 人员滞留（多边形区域，停留超阈值告警）
  - 翻越围栏（线段区域，跨越即告警）
- **区域可视化编辑** — 在背景图上绘制多边形/线段，配置监控区域和阈值
- **实时告警** — WebSocket 推送，同一对象只告警一次，违规解除自动标记
- **告警历史** — 分页查询、筛选、截图查看、一键清空
- **检测统计** — 视频流叠加检测框，实时显示每个摄像头的人数/车数

## 技术栈

| 组件 | 技术 |
|------|------|
| 后端框架 | FastAPI + Uvicorn |
| 目标检测 | YOLOv8 (ultralytics) |
| 目标跟踪 | ByteTrack |
| 视频处理 | OpenCV |
| 几何计算 | Shapely |
| 数据库 | SQLite + SQLAlchemy |
| 前端 | 原生 HTML/CSS/JS |
| 实时通信 | WebSocket |

## 项目结构

```
├── main.py                  # 应用入口、路由、视频流端点
├── database.py              # 数据库连接
├── models.py                # SQLAlchemy 模型
├── routers/
│   ├── cameras.py           # 摄像头 CRUD
│   ├── regions.py           # 监控区域 CRUD
│   └── alerts.py            # 告警查询、处理、清空
├── services/
│   ├── camera_thread.py     # 视频采集 + 推理线程
│   ├── alert_engine.py      # 告警引擎（检测逻辑）
│   ├── video_understanding.py # 视频理解引擎（目标检测 + 行为识别）
│   └── ws_manager.py        # WebSocket 连接管理
├── templates/
│   ├── index.html           # 实时监控页
│   ├── alerts.html          # 告警历史页
│   ├── cameras.html         # 摄像头管理页
│   └── editor.html          # 区域编辑器页
├── static/
│   ├── snapshots/           # 告警截图
│   └── backgrounds/         # 区域编辑器背景图
├── park_monitor.db          # SQLite 数据库
├── Dockerfile               # Docker 构建文件
└── pyproject.toml           # 项目依赖
```

## 快速开始

### 环境要求

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) 包管理器

### 本地运行

```bash
# 安装依赖
uv sync

# 启动服务
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

访问 http://localhost:8000 即可使用。

### Docker 部署

```bash
# 构建镜像（x86 兼容）
docker build -t park-monitor .

# 运行容器
docker run -d -p 8000:8000 \
  -v $(pwd)/park_monitor.db:/app/park_monitor.db \
  --name park-monitor \
  park-monitor
```

如需容器直接访问宿主机网络（RTSP 摄像头在局域网内）：

```bash
docker run -d --network host \
  -v $(pwd)/park_monitor.db:/app/park_monitor.db \
  --name park-monitor \
  park-monitor
```

## 使用流程

1. **添加摄像头** — 在「摄像头管理」页面录入 RTSP 地址
2. **截取背景** — 在「区域编辑器」选择摄像头，点击「截取背景图」
3. **绘制区域** — 选择区域类型，在背景图上绘制多边形或线段
4. **设置阈值** — 配置全局阈值或单独设置每个区域的阈值（秒）
5. **保存区域** — 点击「保存所有区域」，系统自动开始检测
6. **查看监控** — 在「实时监控」页面查看视频流、检测统计和实时告警

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/cameras` | 获取摄像头列表 |
| POST | `/api/cameras` | 添加摄像头 |
| PUT | `/api/cameras/{id}` | 更新摄像头 |
| DELETE | `/api/cameras/{id}` | 删除摄像头 |
| GET | `/api/regions` | 获取区域列表 |
| POST | `/api/regions` | 创建区域 |
| PUT | `/api/regions/{id}` | 更新区域 |
| DELETE | `/api/regions/{id}` | 删除区域 |
| GET | `/api/alerts` | 查询告警（分页、筛选） |
| PUT | `/api/alerts/{id}/resolve` | 标记告警已处理 |
| DELETE | `/api/alerts/clear_all` | 清空所有告警并重置检测状态 |
| GET | `/api/stats` | 获取各摄像头检测统计（人数/车数） |
| GET | `/stream/{camera_id}` | MJPEG 视频流 |
| POST | `/api/cameras/{id}/capture_bg` | 截取背景图 |
| WS | `/ws/alerts` | 告警实时推送 |
