"""
Emotion Detector Module
Detects facial emotion from a video frame using Face Detection + CNN.
Improved: histogram equalization, face padding, confidence filtering.
"""
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# Setup Face Detection
import mediapipe_compat
mp_face = mediapipe_compat.face_detection


class EmotionDetector:
    """Detects faces and classifies emotion from video frames."""

    EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    IMG_SIZE = 48  # FER2013 standard input size
    EMOTION_CONFIDENCE_THRESHOLD = 0.35  # Minimum confidence to accept a prediction

    def __init__(self, model_path="emotion_model.h5", detection_confidence=0.5, skip_frames=5):
        """
        Args:
            model_path: Path to the trained emotion classification model.
            detection_confidence: Minimum confidence for face detection.
            skip_frames: Run detection every N frames (for performance).
        """
        # Load emotion classification model
        try:
            self.model = tf.keras.models.load_model(model_path)
            print(f"Emotion model loaded from {model_path}")
            self.model_loaded = True
        except Exception as e:
            print(f"Warning: Could not load emotion model: {e}")
            print("Emotion detection will be disabled. Train with: python train/train_emotion_model.py")
            self.model_loaded = False

        # Initialize Face Detection
        self.face_detector = mp_face.FaceDetection(
            model_selection=0,  # 0 = short-range (< 2m), best for webcam
            min_detection_confidence=detection_confidence
        )

        self.skip_frames = skip_frames
        self.frame_count = 0

        # Cache last result for skipped frames
        self._last_emotion = "Neutral"
        self._last_confidence = 0.0
        self._last_bbox = None

        # CLAHE for histogram equalization (improves contrast in dark/bright conditions)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _preprocess_face(self, face_bgr):
        """
        Enhanced preprocessing pipeline for the emotion CNN.
        1. Convert to grayscale
        2. Apply CLAHE (Adaptive Histogram Equalization) for better contrast
        3. Resize to 48x48
        4. Normalize to [0, 1]
        """
        face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        # CLAHE dramatically improves accuracy in varied lighting
        face_eq = self._clahe.apply(face_gray)

        face_resized = cv2.resize(face_eq, (self.IMG_SIZE, self.IMG_SIZE))
        face_input = face_resized.reshape(1, self.IMG_SIZE, self.IMG_SIZE, 1) / 255.0
        return face_input

    def detect(self, frame_rgb, frame_bgr):
        """
        Detect face and classify emotion.

        Args:
            frame_rgb: The video frame in RGB format (for face detection).
            frame_bgr: The video frame in BGR format (for grayscale conversion).

        Returns:
            tuple: (emotion_label: str, face_bbox: (x, y, w, h) or None)
        """
        if not self.model_loaded:
            return "Neutral", None

        self.frame_count += 1

        # Skip frames for performance
        if self.frame_count % self.skip_frames != 0:
            return self._last_emotion, self._last_bbox

        h_frame, w_frame, _ = frame_rgb.shape
        results = self.face_detector.process(frame_rgb)

        if not results.detections:
            self._last_bbox = None
            return self._last_emotion, None

        # Use the first detected face (largest, closest to camera)
        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box

        # Convert relative coordinates to pixel coordinates
        # Add 20% padding around the face for better emotion recognition
        pad_x = bbox.width * 0.2
        pad_y = bbox.height * 0.2
        x = max(0, int((bbox.xmin - pad_x) * w_frame))
        y = max(0, int((bbox.ymin - pad_y) * h_frame))
        w = int((bbox.width + 2 * pad_x) * w_frame)
        h = int((bbox.height + 2 * pad_y) * h_frame)

        # Clamp to frame bounds
        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        # Crop face region
        face_crop = frame_bgr[y:y2, x:x2]
        if face_crop.size == 0:
            return self._last_emotion, None

        # Enhanced preprocessing
        face_input = self._preprocess_face(face_crop)

        # Predict emotion
        prediction = self.model.predict(face_input, verbose=0)
        confidence = float(np.max(prediction))
        emotion_idx = np.argmax(prediction)

        # Only update if confidence exceeds threshold
        if confidence >= self.EMOTION_CONFIDENCE_THRESHOLD:
            emotion_label = self.EMOTION_LABELS[emotion_idx]
            self._last_emotion = emotion_label
            self._last_confidence = confidence

        # Report bbox without the padding (for clean face rectangle drawing)
        actual_x = max(0, int(bbox.xmin * w_frame))
        actual_y = max(0, int(bbox.ymin * h_frame))
        actual_w = int(bbox.width * w_frame)
        actual_h = int(bbox.height * h_frame)
        self._last_bbox = (actual_x, actual_y, actual_w, actual_h)

        return self._last_emotion, self._last_bbox

    def release(self):
        """Release resources."""
        self.face_detector.close()
