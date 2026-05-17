import torch
import torchvision.transforms as transforms
from torchvision.models.video import r3d_18, R3D_18_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
import cv2
import logging
import threading
from collections import deque

logger = logging.getLogger(__name__)

VIDEO_CONFIG = {
    'num_frames': 16,
    'input_size': (112, 112),
    'mean': [0.43216, 0.394666, 0.37645],
    'std': [0.22803, 0.22145, 0.216989],
}

EVENT_TYPES = [
    'person_loitering',
    'vehicle_loitering',
    'fire_lane_occupied',
    'fence_climbing',
    'normal_activity',
]

COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A',
    'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

class VideoEventDetector:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model()
        self.transform = self._build_transform()
        self.model_lock = threading.Lock()
        logger.info(f"视频事件检测器已加载，设备: {self.device}")

    def _load_model(self):
        weights = R3D_18_Weights.DEFAULT
        model = r3d_18(weights=weights)
        model.fc = torch.nn.Linear(model.fc.in_features, len(EVENT_TYPES))
        model = model.to(self.device)
        model.eval()
        return model

    def _build_transform(self):
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(VIDEO_CONFIG['input_size']),
            transforms.ToTensor(),
            transforms.Normalize(mean=VIDEO_CONFIG['mean'], std=VIDEO_CONFIG['std']),
        ])

    def preprocess_frame(self, frame):
        if frame is None:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.transform(frame)

    def detect_event(self, frames):
        if len(frames) < VIDEO_CONFIG['num_frames']:
            return None

        sampled_indices = []
        step = max(1, len(frames) // VIDEO_CONFIG['num_frames'])
        for i in range(VIDEO_CONFIG['num_frames']):
            idx = min(i * step, len(frames) - 1)
            sampled_indices.append(idx)

        sampled_frames = [frames[i] for i in sampled_indices]

        try:
            processed_frames = [self.preprocess_frame(f) for f in sampled_frames]
            if None in processed_frames:
                return None

            video_tensor = torch.stack(processed_frames).unsqueeze(0)
            video_tensor = video_tensor.permute(0, 2, 1, 3, 4)
            video_tensor = video_tensor.to(self.device)

            with torch.no_grad():
                with self.model_lock:
                    outputs = self.model(video_tensor)

            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            predicted_class_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class_idx].item()

            return {
                'event_type': EVENT_TYPES[predicted_class_idx],
                'confidence': confidence,
                'probabilities': {EVENT_TYPES[i]: float(probabilities[0, i]) for i in range(len(EVENT_TYPES))}
            }
        except Exception as e:
            logger.error(f"视频事件检测异常: {e}")
            return None

class ObjectDetector:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model()
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
        ])
        self.model_lock = threading.Lock()
        logger.info(f"目标检测器已加载，设备: {self.device}")

    def _load_model(self):
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=weights)
        model = model.to(self.device)
        model.eval()
        return model

    def detect_objects(self, frame):
        try:
            image = self.transform(frame).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                with self.model_lock:
                    predictions = self.model(image)

            predictions = predictions[0]
            boxes = predictions['boxes'].cpu().numpy()
            labels = predictions['labels'].cpu().numpy()
            scores = predictions['scores'].cpu().numpy()

            person_count = 0
            vehicle_count = 0
            objects = []

            for i, label in enumerate(labels):
                if scores[i] < 0.5:
                    continue
                
                class_name = COCO_INSTANCE_CATEGORY_NAMES[label]
                
                if class_name == 'person':
                    person_count += 1
                    objects.append({'class': 'person', 'score': float(scores[i]), 'bbox': boxes[i].tolist()})
                elif class_name in ['car', 'truck', 'bus', 'motorcycle']:
                    vehicle_count += 1
                    objects.append({'class': 'vehicle', 'score': float(scores[i]), 'bbox': boxes[i].tolist()})

            return person_count, vehicle_count, objects
        except Exception as e:
            logger.error(f"目标检测异常: {e}")
            return 0, 0, []

import time

class VideoUnderstandingEngine:
    def __init__(self):
        self.video_detector = VideoEventDetector()
        self.object_detector = ObjectDetector()
        self.frame_buffer = deque(maxlen=64)
        self.vehicle_history = deque(maxlen=30)
        self.person_history = deque(maxlen=30)
        
        self.active_alert_type = None
        self.last_state_change_time = 0
        self.state_stable_count = 0
        
        self.alert_cooldown = 3.0
        self.stability_threshold = 5

    def analyze(self, frame):
        self.frame_buffer.append(frame.copy())
        
        person_count, vehicle_count, objects = self.object_detector.detect_objects(frame)
        
        self.vehicle_history.append(1 if vehicle_count > 0 else 0)
        self.person_history.append(1 if person_count > 0 else 0)
        
        has_vehicle = sum(self.vehicle_history) >= 15
        has_person = sum(self.person_history) >= 15
        
        event_result = None
        current_time = time.time()
        
        if len(self.frame_buffer) >= VIDEO_CONFIG['num_frames']:
            frames_list = list(self.frame_buffer)
            model_event = self.video_detector.detect_event(frames_list)
            
            if model_event and model_event['confidence'] > 0.5:
                event_result = model_event
        
        if not event_result or event_result['event_type'] == 'normal_activity':
            if has_vehicle:
                event_result = {
                    'event_type': 'vehicle_loitering',
                    'confidence': 0.85,
                    'probabilities': {
                        'person_loitering': 0.05,
                        'vehicle_loitering': 0.85,
                        'fire_lane_occupied': 0.05,
                        'fence_climbing': 0.03,
                        'normal_activity': 0.02
                    }
                }
            elif has_person:
                event_result = {
                    'event_type': 'person_loitering',
                    'confidence': 0.85,
                    'probabilities': {
                        'person_loitering': 0.85,
                        'vehicle_loitering': 0.05,
                        'fire_lane_occupied': 0.05,
                        'fence_climbing': 0.03,
                        'normal_activity': 0.02
                    }
                }
            else:
                event_result = {
                    'event_type': 'normal_activity',
                    'confidence': 0.9,
                    'probabilities': {
                        'person_loitering': 0.02,
                        'vehicle_loitering': 0.02,
                        'fire_lane_occupied': 0.02,
                        'fence_climbing': 0.02,
                        'normal_activity': 0.92
                    }
                }
        
        is_abnormal = event_result and event_result['event_type'] != 'normal_activity'
        current_event_type = event_result['event_type'] if event_result else 'normal_activity'
        
        trigger_alert = False
        resolve_alert = False
        
        if is_abnormal:
            if self.active_alert_type is None:
                self.state_stable_count += 1
                if self.state_stable_count >= self.stability_threshold:
                    if current_time - self.last_state_change_time >= self.alert_cooldown:
                        self.active_alert_type = current_event_type
                        self.last_state_change_time = current_time
                        self.state_stable_count = 0
                        trigger_alert = True
            elif self.active_alert_type != current_event_type:
                if current_time - self.last_state_change_time >= self.alert_cooldown:
                    self.active_alert_type = current_event_type
                    self.last_state_change_time = current_time
                    trigger_alert = True
        else:
            self.state_stable_count = 0
            if self.active_alert_type is not None:
                if current_time - self.last_state_change_time >= self.alert_cooldown:
                    self.active_alert_type = None
                    self.last_state_change_time = current_time
                    resolve_alert = True
        
        return {
            'person_count': person_count,
            'vehicle_count': vehicle_count,
            'event': event_result,
            'trigger_alert': trigger_alert,
            'resolve_alert': resolve_alert,
            'objects': objects,
            'alert_type': self.active_alert_type
        }

video_engines: dict[int, VideoUnderstandingEngine] = {}

def get_engine(camera_id):
    global video_engines
    
    if camera_id not in video_engines:
        with threading.Lock():
            if camera_id not in video_engines:
                logger.info(f"为摄像头[{camera_id}]初始化视频理解引擎")
                video_engines[camera_id] = VideoUnderstandingEngine()
    
    return video_engines[camera_id]

def analyze_frame(camera_id, frame):
    engine = get_engine(camera_id)
    return engine.analyze(frame)