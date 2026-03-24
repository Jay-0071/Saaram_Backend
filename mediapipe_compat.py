"""
MediaPipe Compatibility Shim
Wraps the modern mediapipe.tasks API to expose the legacy mp.solutions-style
interface so that existing code works without modification on Python 3.11+ Windows.
"""
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import cv2
import numpy as np
import os

# ────────────────────────────────────────────────────────
# Data classes that mimic the old mp.solutions result objects
# ────────────────────────────────────────────────────────

class _Landmark:
    """Mimics mediapipe.framework.formats.landmark_pb2.NormalizedLandmark"""
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _HandLandmarkList:
    """Mimics a single hand's landmarks (has .landmark attribute)."""
    def __init__(self, landmarks):
        self.landmark = landmarks


class _HandsResult:
    """Mimics the result from mp.solutions.hands.Hands.process()."""
    def __init__(self, hand_landmarks_list):
        # List of _HandLandmarkList, or None if no hands detected
        if hand_landmarks_list:
            self.multi_hand_landmarks = hand_landmarks_list
        else:
            self.multi_hand_landmarks = None


class _RelativeBoundingBox:
    """Mimics mp detection relative bounding box."""
    def __init__(self, xmin, ymin, width, height):
        self.xmin = xmin
        self.ymin = ymin
        self.width = width
        self.height = height


class _LocationData:
    def __init__(self, bbox):
        self.relative_bounding_box = bbox


class _Detection:
    def __init__(self, location_data):
        self.location_data = location_data


class _FaceDetectionResult:
    """Mimics the result from mp.solutions.face_detection.FaceDetection.process()."""
    def __init__(self, detections):
        self.detections = detections if detections else None


# ────────────────────────────────────────────────────────
# Wrapper classes that expose the old .process() / .close() interface
# ────────────────────────────────────────────────────────

HAND_MODEL = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


class HandsCompat:
    """Drop-in replacement for mp.solutions.hands.Hands"""
    def __init__(self, static_image_mode=False, max_num_hands=1,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    def process(self, rgb_frame):
        """Accepts an RGB numpy array, returns a legacy-style result."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(mp_image)

        if not result.hand_landmarks:
            return _HandsResult(None)

        all_hands = []
        for hand_lms in result.hand_landmarks:
            landmarks = [_Landmark(lm.x, lm.y, lm.z) for lm in hand_lms]
            all_hands.append(_HandLandmarkList(landmarks))
        return _HandsResult(all_hands)

    def close(self):
        pass


class FaceDetectionCompat:
    """Drop-in replacement for mp.solutions.face_detection.FaceDetection
       Uses OpenCV Haar cascades since MediaPipe Tasks face model is hard to fetch."""
    def __init__(self, model_selection=0, min_detection_confidence=0.5):
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self._min_conf = min_detection_confidence

    def process(self, rgb_frame):
        """Accepts an RGB numpy array, returns a legacy-style result.
        Only returns the LARGEST face (closest to camera)."""
        h, w, _ = rgb_frame.shape
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=7, minSize=(100, 100))

        if len(faces) == 0:
            return _FaceDetectionResult(None)

        # Pick only the largest face (closest to camera)
        largest = max(faces, key=lambda f: f[2] * f[3])
        fx, fy, fw, fh = largest
        rel_bbox = _RelativeBoundingBox(
            xmin=fx / w, ymin=fy / h,
            width=fw / w, height=fh / h)
        return _FaceDetectionResult([_Detection(_LocationData(rel_bbox))])

    def close(self):
        pass


# ────────────────────────────────────────────────────────
# Module-level namespace that mimics mp.solutions.hands / face_detection
# ────────────────────────────────────────────────────────

class _HandsModule:
    Hands = HandsCompat

class _FaceDetectionModule:
    FaceDetection = FaceDetectionCompat

hands = _HandsModule()
face_detection = _FaceDetectionModule()
