import cv2

from config import BLUR_STRENGTH, COLOR_TEXT_GLOW, COLOR_TEXT_MAIN, COLOR_TEXT_SHADOW


def draw_centered_text(frame, text, font_scale=2.5, thickness=6):
    height, width, _ = frame.shape
    font = cv2.FONT_HERSHEY_DUPLEX

    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = (width - text_width) // 2
    y = (height + text_height) // 2

    cv2.putText(
        frame,
        text,
        (x + 4, y + 4),
        font,
        font_scale,
        COLOR_TEXT_SHADOW,
        thickness + 4,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        COLOR_TEXT_GLOW,
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        COLOR_TEXT_MAIN,
        thickness,
        cv2.LINE_AA,
    )


def apply_blur_effect(frame):
    kernel_size = BLUR_STRENGTH
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
