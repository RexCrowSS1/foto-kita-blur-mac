from config import FINGER_CLOSED_THRESHOLD, FINGER_OPEN_THRESHOLD
from utils.math import distance_2d

WRIST = 0
THUMB_CMC = 1
THUMB_IP = 3
THUMB_TIP = 4

INDEX = 1
MIDDLE = 2
RING = 3
PINKY = 4

_MAIN_FINGER_JOINTS = (
    (8, 5, 6),
    (12, 9, 10),
    (16, 13, 14),
    (20, 17, 18),
)
_MIN_REFERENCE_LENGTH = 0.001


def get_finger_extensions(landmarks):
    thumb_base = distance_2d(landmarks[THUMB_IP], landmarks[THUMB_CMC])
    if thumb_base > _MIN_REFERENCE_LENGTH:
        thumb_tip_distance = distance_2d(landmarks[THUMB_TIP], landmarks[THUMB_CMC])
        thumb_extension = thumb_tip_distance / thumb_base
    else:
        thumb_extension = 0.0

    extensions = [thumb_extension]
    for tip_id, mcp_id, pip_id in _MAIN_FINGER_JOINTS:
        base = distance_2d(landmarks[pip_id], landmarks[mcp_id])
        if base > _MIN_REFERENCE_LENGTH:
            extensions.append(distance_2d(landmarks[tip_id], landmarks[mcp_id]) / base)
        else:
            extensions.append(0.0)

    return extensions


def _only_finger_up(landmarks, finger_index):
    extensions = get_finger_extensions(landmarks)
    if extensions[finger_index] < FINGER_OPEN_THRESHOLD:
        return False

    return all(
        extensions[i] < FINGER_CLOSED_THRESHOLD
        for i in (INDEX, MIDDLE, RING, PINKY)
        if i != finger_index
    )


def is_middle_finger(landmarks):
    return _only_finger_up(landmarks, MIDDLE)


def is_index_up(landmarks):
    return _only_finger_up(landmarks, INDEX)


def is_peace_sign(landmarks):
    wrist = landmarks[WRIST]

    def tip_past_pip(tip_idx, pip_idx):
        tip_distance = distance_2d(landmarks[tip_idx], wrist)
        pip_distance = distance_2d(landmarks[pip_idx], wrist)
        return tip_distance > pip_distance

    def tip_before_pip(tip_idx, pip_idx):
        tip_distance = distance_2d(landmarks[tip_idx], wrist)
        pip_distance = distance_2d(landmarks[pip_idx], wrist)
        return tip_distance < pip_distance

    return (
        tip_past_pip(8, 6)
        and tip_past_pip(12, 10)
        and tip_before_pip(16, 14)
        and tip_before_pip(20, 18)
    )
