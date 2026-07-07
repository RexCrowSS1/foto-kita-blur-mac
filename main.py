import os

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2

from config import MODEL_FILENAME, MODEL_PATH, WINDOW_NAME
from detector.gesture import is_index_up, is_middle_finger, is_peace_sign
from detector.hand import create_landmarker, frame_to_mp_image
from renderer.overlay import apply_blur_effect, draw_centered_text


def _validate_model():
    if os.path.exists(MODEL_PATH):
        return

    print(f"Model '{MODEL_FILENAME}' tidak ditemukan di folder proyek.")
    print(
        "Silakan unduh hand_landmarker.task dari rilis MediaPipe:\n"
        "https://github.com/google/mediapipe/tree/master/mediapipe/tasks/"
    )
    raise SystemExit(1)


def _overlay_for_counts(middle_count, index_count):
    if middle_count >= 2:
        return "FUCEK BANGET", 2.5, 7
    if middle_count == 1:
        return "FUCEK", 3.0, 8
    if index_count >= 2:
        return "GOAT", 3.5, 8
    return None


def main():
    _validate_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Gagal mengakses kamera.")
        return

    gesture_checkers = {
        "middle_finger": is_middle_finger,
        "index_up": is_index_up,
        "peace_sign": is_peace_sign,
    }

    with create_landmarker() as landmarker:
        print("Tekan 'q' untuk keluar.")
        print("Gesture yang dikenali:")
        print("  Jari tengah (1 tangan) -> FUCEK")
        print("  Jari tengah (2 tangan) -> FUCEK BANGET")
        print("  Telunjuk ke atas (2 tangan) -> GOAT")
        print("  Peace sign -> BLUR EFFECT")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            result = landmarker.detect(frame_to_mp_image(frame))
            counts = {name: 0 for name in gesture_checkers}

            for landmarks in result.hand_landmarks or []:
                for name, checker in gesture_checkers.items():
                    if checker(landmarks):
                        counts[name] += 1

            if counts["peace_sign"] >= 1:
                frame = apply_blur_effect(frame)

            overlay = _overlay_for_counts(counts["middle_finger"], counts["index_up"])
            if overlay:
                text, scale, thickness = overlay
                draw_centered_text(frame, text, font_scale=scale, thickness=thickness)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
