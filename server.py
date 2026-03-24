import os
import cv2
import numpy as np
import base64
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import tensorflow as tf

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import our custom modules
from mediapipe_compat import hands, face_detection
from emotion_detector import EmotionDetector
from nlp_module import nlp_process
from ml_translator import translate_and_speak, translate_text, speak_text #Wait ml_translator is correct let me fix that
from emotion_tts import speak
from utils import get_bbox, draw_hand_skeleton

app = FastAPI()

# Allow CORS since frontend is a separate html file (or potentially served elsewhere)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load sign language model (same logic as app_gui.py)
print("Loading Sign Language model...")
_is_legacy = tf.version.VERSION.startswith("2.10.") or tf.version.VERSION.startswith("2.11.")
if _is_legacy:
    cnn_model = tf.keras.models.load_model('cnn26_model.h5', compile=False)
else:
    cnn_model = tf.keras.models.load_model('cnn26_model.h5', compile=False, safe_mode=False)

# Initialize Mediapipe — two detectors: one for full-frame, one for crop re-detection
# This matches the exact pipeline used in app_gui.py and data_collection_final.py
mp_hands_full = hands.Hands(
    static_image_mode=False, max_num_hands=1,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_hands_crop = hands.Hands(
    static_image_mode=False, max_num_hands=1,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize Emotion Detector (loads FER2013 model internally)
print("Loading Emotion model...")
emotion_detector = EmotionDetector()

# Constants — must match training data collection exactly
IMG_SIZE = 400
INPUT_SIZE = 400  # Model expects 400x400x3
OFFSET = 15

def predict_sign(frame, rgb_frame, landmarks):
    """Two-stage prediction pipeline matching app_gui.py / data_collection_final.py:
    1. Use full-frame landmarks to get bounding box & crop
    2. Re-run MediaPipe on the cropped image
    3. Draw skeleton from cropped landmarks on a 400x400 white canvas
    4. Feed that to the CNN
    """
    h, w, _ = frame.shape
    x, y, box_w, box_h = get_bbox(landmarks.landmark, w, h)
    
    # Crop the hand region with offset
    y1 = max(0, y - OFFSET)
    y2 = min(h, y + box_h + OFFSET)
    x1 = max(0, x - OFFSET)
    x2 = min(w, x + box_w + OFFSET)
    
    if x2 <= x1 or y2 <= y1:
        return "", 0.0, None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "", 0.0, None

    # Stage 2: Re-detect hand in the cropped image
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    hc, wc, _ = crop_rgb.shape
    res_crop = mp_hands_crop.process(crop_rgb)

    if not res_crop.multi_hand_landmarks:
        return "", 0.0, None

    crop_lms = res_crop.multi_hand_landmarks[0]

    # Draw skeleton using CROPPED landmarks (matches training data)
    ox = ((IMG_SIZE - box_w) // 2) - 15
    oy = ((IMG_SIZE - box_h) // 2) - 15

    skeleton_img = draw_hand_skeleton(
        crop_lms.landmark, wc, hc,
        canvas_size=IMG_SIZE, offset_x=ox, offset_y=oy
    )
    
    # CNN prediction — model expects (1, 400, 400, 3)
    img_input = cv2.resize(skeleton_img, (INPUT_SIZE, INPUT_SIZE))
    pred = cnn_model.predict(img_input.reshape(1, INPUT_SIZE, INPUT_SIZE, 3), verbose=0)
    
    idx = np.argmax(pred)
    confidence = float(np.max(pred))
    
    label = chr(idx + 65)  # A-Z
    return label, confidence, skeleton_img

@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    print("Client connected via WebSocket.")
    
    # Keep track of prediction history for this connection
    from collections import deque, Counter
    pred_queue = deque(maxlen=15)
    
    try:
        while True:
            # Receive base64 image from client
            b64_data = await websocket.receive_text()
            
            # Decode base64 to OpenCV image
            if b64_data.startswith('data:image'):
                b64_data = b64_data.split(',')[1]
                
            img_bytes = base64.b64decode(b64_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
                
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb_frame.shape
            
            # 1. Emotion Detection
            emotion, face_bbox = emotion_detector.detect(rgb_frame, frame)
            if emotion is None:
                emotion = "Neutral"
                
            # 2. Hand Tracking & Sign Prediction (two-stage pipeline)
            hand_result = mp_hands_full.process(rgb_frame)
            
            smoothed_char = ""
            confidence = 0.0
            skeleton_b64 = ""
            out_landmarks = None
            
            if hand_result.multi_hand_landmarks:
                marks = hand_result.multi_hand_landmarks[0]
                result = predict_sign(frame, rgb_frame, marks)
                sign_char, confidence, skeleton_img = result[0], result[1], result[2]
                
                # Smooth the predictions using history
                if confidence > 0.7:
                    pred_queue.append(sign_char)
                else:
                    pred_queue.append("")  # dilute queue if confidence is low
                    
                if len(pred_queue) > 0:
                    counts = Counter(pred_queue)
                    most_common = counts.most_common(1)[0]
                    # Accept if the most common prediction appears at least 5 times out of 15
                    if most_common[1] >= 5 and most_common[0] != "":
                        smoothed_char = most_common[0]
                
                # Format landmarks for JSON
                out_landmarks = [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in marks.landmark]
                
                # Convert skeleton to base64
                if skeleton_img is not None:
                    _, buffer = cv2.imencode('.jpg', skeleton_img)
                    skeleton_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')
            else:
                # Clear queue rapidly when hand disappears
                if len(pred_queue) > 0:
                    pred_queue.clear()
            
            # Format face bbox for JSON
            bbox_list = None
            if face_bbox is not None:
                bbox_list = [face_bbox[0], face_bbox[1], face_bbox[2], face_bbox[3]]
                
            # Send results back
            response = {
                "emotion": emotion,
                "letter": smoothed_char,
                "confidence": confidence,
                "skeleton": skeleton_b64,
                "face_bbox": bbox_list,
                "hand_landmarks": out_landmarks
            }
            await websocket.send_json(response)
            
    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        import traceback
        print(f"WebSocket Error: {e}")
        traceback.print_exc()

class NlpRequest(BaseModel):
    sentence: str

@app.post("/api/nlp")
def nlp_endpoint(req: NlpRequest):
    corrected = nlp_process(req.sentence.strip())
    return {"corrected": corrected}

class SpeakRequest(BaseModel):
    text: str
    emotion: str = "Neutral"
    lang: str = "en"

@app.post("/api/tts")
def tts_endpoint(req: SpeakRequest):
    # This endpoint will generate the MP3 using ElevenLabs/gTTS
    import time
    from emotion_tts import client as el_english_client
    from ml_translator import _el_client as el_ml_client, _VOICE_IDS
    from gtts import gTTS

    filename = f"static/temp_{int(time.time()*1000)}.mp3"
    os.makedirs("static", exist_ok=True)
    
    text = req.text.strip()
    if not text:
        return {"error": "No text provided"}

    use_gtts = True

    # Attempt ElevenLabs English
    if req.lang == "en" and el_english_client:
        try:
            voice_id = _VOICE_IDS.get(req.emotion, _VOICE_IDS["Neutral"])
            audio_generator = el_english_client.text_to_speech.convert(
                voice_id=voice_id,
                text=text,
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )
            with open(filename, "wb") as f:
                for chunk in audio_generator: f.write(chunk)
            use_gtts = False
        except Exception as e:
            print(f"EL English error: {e}")

    # Attempt ElevenLabs Translated
    elif req.lang != "en" and el_ml_client:
        try:
            # Need to translate first
            translated = translate_text(text, req.lang)
            text = translated # use translated text for TTS
            
            voice_id = _VOICE_IDS.get(req.emotion, _VOICE_IDS["Neutral"])
            audio_generator = el_ml_client.text_to_speech.convert(
                voice_id=voice_id,
                text=text,
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )
            with open(filename, "wb") as f:
                for chunk in audio_generator: f.write(chunk)
            use_gtts = False
        except Exception as e:
            print(f"EL ML error: {e}")
            
    # Fallback to gTTS
    if use_gtts:
        if req.lang != "en":
            text = translate_text(text, req.lang)
        tts = gTTS(text=text, lang=req.lang)
        tts.save(filename)

    return {"audio_url": f"/{filename}", "spoken_text": text}

# Mount static folder for audio files and frontend
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("frontend/index.html")

@app.get("/index.css")
def css():
    return FileResponse("frontend/index.css")

@app.get("/index.js")
def js():
    return FileResponse("frontend/index.js")

@app.get("/app")
def app_route():
    return FileResponse("frontend/app.html")

@app.get("/app.js")
def app_js_route():
    return FileResponse("frontend/app.js")

@app.get("/assets/{path:path}")
def assets(path: str):
    return FileResponse(f"frontend/assets/{path}")
