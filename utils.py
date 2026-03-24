"""
Shared Utilities for SAARAM
Common functions used across multiple modules.
"""
import cv2
import numpy as np

# Hand skeleton connections (MediaPipe 21-landmark model)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (5, 6), (6, 7), (7, 8),               # Index
    (9, 10), (10, 11), (11, 12),           # Middle
    (13, 14), (14, 15), (15, 16),          # Ring
    (17, 18), (18, 19), (19, 20),          # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
    (0, 5), (0, 17),                       # Wrist
]


def get_bbox(landmarks, img_w, img_h):
    """Compute bounding box from hand landmarks.
    
    Args:
        landmarks: List of landmark objects with .x, .y attributes.
        img_w: Frame width in pixels.
        img_h: Frame height in pixels.
        
    Returns:
        Tuple (x_min, y_min, width, height) in pixel coordinates.
    """
    x_min, y_min = img_w, img_h
    x_max, y_max = 0, 0
    for lm in landmarks:
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        if x < x_min: x_min = x
        if x > x_max: x_max = x
        if y < y_min: y_min = y
        if y > y_max: y_max = y
    return x_min, y_min, x_max - x_min, y_max - y_min


def draw_hand_skeleton(landmarks, crop_w, crop_h, canvas_size=400,
                       offset_x=0, offset_y=0):
    """Draw a hand skeleton on a white canvas from landmark coordinates.
    
    Args:
        landmarks: List of landmark objects with .x, .y attributes.
        crop_w: Width of the cropped hand image.
        crop_h: Height of the cropped hand image.
        canvas_size: Size of the output square canvas.
        offset_x: Horizontal offset for centering the skeleton.
        offset_y: Vertical offset for centering the skeleton.
        
    Returns:
        A (canvas_size x canvas_size x 3) uint8 numpy array with the skeleton drawn.
    """
    white = np.ones((canvas_size, canvas_size, 3), np.uint8) * 255
    pts = [[int(lm.x * crop_w), int(lm.y * crop_h)] for lm in landmarks]

    # Draw connections (green lines)
    for a, b in HAND_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(white,
                     (pts[a][0] + offset_x, pts[a][1] + offset_y),
                     (pts[b][0] + offset_x, pts[b][1] + offset_y),
                     (0, 255, 0), 3)

    # Draw landmark dots (red circles)
    for i in range(min(21, len(pts))):
        cv2.circle(white,
                   (pts[i][0] + offset_x, pts[i][1] + offset_y),
                   2, (0, 0, 255), 1)

    return white
