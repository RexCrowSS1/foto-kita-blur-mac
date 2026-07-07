import cv2
import numpy as np

from mediapipe.tasks.python.core import base_options as base_options_lib
from mediapipe.tasks.python.vision import hand_landmarker as hl_module
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)

from config import (
    MAX_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_PATH,
)

HandLandmarker = hl_module.HandLandmarker
HandLandmarkerOptions = hl_module.HandLandmarkerOptions


def create_landmarker():
    options = HandLandmarkerOptions(
        base_options=base_options_lib.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return HandLandmarker.create_from_options(options)


def frame_to_mp_image(frame):
    height, width, _ = frame.shape
    side = min(height, width)
    x0 = (width - side) // 2
    y0 = (height - side) // 2
    square = frame[y0:y0 + side, x0:x0 + side]

    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
    return mp_image.Image(mp_image.ImageFormat.SRGB, np.ascontiguousarray(rgb))
