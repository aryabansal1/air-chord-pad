"""MediaPipe HandLandmarker setup (model file is downloaded on first use)."""
import urllib.request
from pathlib import Path

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def model_path():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def make_landmarker(num_hands=1, video=False, min_conf=0.5):
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path()),
        running_mode=mode, num_hands=num_hands,
        min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf))
