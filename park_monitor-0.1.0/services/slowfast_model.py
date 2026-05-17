import torch
import torchvision.transforms as transforms
from torchvision.models.video import r3d_18, R3D_18_Weights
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

CLASS_NAMES = [
    'person_loitering',
    'vehicle_loitering',
    'fire_lane_occupied',
    'fence_climbing',
    'normal_activity',
]

class VideoUnderstandingModel:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model()
        self.transform = self._build_transform()
        self.model_lock = threading.Lock()
        self.person_count = 0
        self.vehicle_count = 0
        self.person_history = deque(maxlen=30)
        self.vehicle_history = deque(maxlen=30)
        logger.info(f"视频理解模型已加载，设备: {self.device}")

    def _load_model(self):
        weights = R3D_18_Weights.DEFAULT
        model = r3d_18(weights=weights)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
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

    def predict(self, frames):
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

            self._update_counts(predicted_class_idx, probabilities)

            return {
                'class_name': CLASS_NAMES[predicted_class_idx],
                'confidence': confidence,
                'probabilities': {CLASS_NAMES[i]: float(probabilities[0, i]) for i in range(len(CLASS_NAMES))},
                'person_count': self.person_count,
                'vehicle_count': self.vehicle_count,
            }
        except Exception as e:
            logger.error(f"视频理解推理异常: {e}")
            return None

    def _update_counts(self, class_idx, probabilities):
        probs = probabilities[0]

        person_loitering_prob = probs[0].item()
        vehicle_loitering_prob = probs[1].item()
        fire_lane_prob = probs[2].item()
        fence_prob = probs[3].item()
        normal_prob = probs[4].item()

        if class_idx == 0 or (class_idx == 4 and person_loitering_prob > 0.3):
            self.person_history.append(1)
        else:
            self.person_history.append(0)

        if class_idx == 1 or (class_idx == 4 and vehicle_loitering_prob > 0.3):
            self.vehicle_history.append(1)
        else:
            self.vehicle_history.append(0)

        self.person_count = sum(self.person_history)
        self.vehicle_count = sum(self.vehicle_history)

camera_models: dict[int, VideoUnderstandingModel] = {}
camera_model_locks: dict[int, threading.Lock] = {}
frame_buffers: dict[int, deque] = {}
last_results: dict[int, dict] = {}

def get_camera_model(camera_id):
    global camera_models, camera_model_locks, frame_buffers

    if camera_id not in camera_models:
        with threading.Lock():
            if camera_id not in camera_models:
                logger.info(f"为摄像头[{camera_id}]加载视频理解模型")
                camera_models[camera_id] = VideoUnderstandingModel()
                camera_model_locks[camera_id] = threading.Lock()
                frame_buffers[camera_id] = deque(maxlen=64)
                last_results[camera_id] = None

    return camera_models[camera_id], frame_buffers[camera_id]

def process_video_sequence(camera_id, frame):
    model, buffer = get_camera_model(camera_id)

    buffer.append(frame.copy())

    if len(buffer) >= VIDEO_CONFIG['num_frames']:
        frames_list = list(buffer)
        result = model.predict(frames_list)

        if result:
            last_results[camera_id] = result
            if result['confidence'] > 0.6:
                return result

    return last_results.get(camera_id)

def get_detection_stats(camera_id):
    result = last_results.get(camera_id)
    if result:
        return {
            "person_count": result.get('person_count', 0),
            "vehicle_count": result.get('vehicle_count', 0),
        }
    return {"person_count": 0, "vehicle_count": 0}