"""
Data Collection Script for SAARAM
Captures hand skeleton images for training the sign language CNN model.
Uses MediaPipe for hand detection and draws skeleton on white background.
"""
import cv2
import numpy as np
import os
import traceback
import argparse

import mediapipe_compat
mp_hands = mediapipe_compat.hands

from utils import get_bbox, draw_hand_skeleton

# ─── Configuration ───
DATASET_DIR = os.path.join(os.path.dirname(__file__), "train", "dataset_new")
IMG_SIZE = 400
OFFSET = 15
SAMPLES_PER_LETTER = 180  # How many samples to auto-collect

# ─── Hand Detectors ───
hd = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
hd2 = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                     min_detection_confidence=0.5, min_tracking_confidence=0.5)


def get_bbox(landmarks, img_w, img_h):
    x_min, y_min = img_w, img_h
    x_max, y_max = 0, 0
    for lm in landmarks:
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        if x < x_min: x_min = x
        if x > x_max: x_max = x
        if y < y_min: y_min = y
        if y > y_max: y_max = y
    return x_min, y_min, x_max - x_min, y_max - y_min


def main():
    c_dir = 'A'
    save_dir = os.path.join(DATASET_DIR, c_dir)
    os.makedirs(save_dir, exist_ok=True)
    count = len(os.listdir(save_dir))

    flag = False
    suv = 0
    step = 1

    capture = cv2.VideoCapture(0)
    print(f"Dataset directory: {DATASET_DIR}")
    print("Controls: N = next letter | A = toggle auto-capture | ESC = quit")

    while True:
        try:
            _, frame = capture.read()
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)
            h_f, w_f, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hd.process(img_rgb)
            skeleton = None

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                x, y, w, h = get_bbox(hand_lms.landmark, w_f, h_f)

                y1 = max(0, y - OFFSET); y2 = min(h_f, y + h + OFFSET)
                x1 = max(0, x - OFFSET); x2 = min(w_f, x + w + OFFSET)
                crop = frame[y1:y2, x1:x2]

                if crop.size > 0:
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    hc, wc, _ = crop_rgb.shape
                    res_c = hd2.process(crop_rgb)

                    if res_c.multi_hand_landmarks:
                        lms = res_c.multi_hand_landmarks[0]
                        ox = ((IMG_SIZE - w) // 2) - 15
                        oy = ((IMG_SIZE - h) // 2) - 15

                        white = draw_hand_skeleton(
                            lms.landmark, wc, hc,
                            canvas_size=IMG_SIZE, offset_x=ox, offset_y=oy)

                        skeleton = np.array(white)
                        cv2.imshow("Skeleton", skeleton)

            frame = cv2.putText(frame, f"Letter={c_dir}  Count={count}  Auto={'ON' if flag else 'OFF'}",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

            if key == ord('n'):
                c_dir = chr(ord(c_dir) + 1)
                if ord(c_dir) > ord('Z'):
                    c_dir = 'A'
                save_dir = os.path.join(DATASET_DIR, c_dir)
                os.makedirs(save_dir, exist_ok=True)
                count = len(os.listdir(save_dir))
                flag = False
                print(f"Switched to letter: {c_dir}")

            if key == ord('a'):
                flag = not flag
                suv = 0
                print(f"Auto-capture: {'ON' if flag else 'OFF'}")

            if flag and skeleton is not None:
                if suv >= SAMPLES_PER_LETTER:
                    flag = False
                    print(f"Finished collecting {SAMPLES_PER_LETTER} samples for '{c_dir}'")
                if step % 3 == 0:
                    filepath = os.path.join(save_dir, f"{count}.jpg")
                    cv2.imwrite(filepath, skeleton)
                    count += 1
                    suv += 1
                step += 1

        except Exception:
            print(traceback.format_exc())

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()