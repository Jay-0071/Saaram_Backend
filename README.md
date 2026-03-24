<div align="center">
  <h1>🤟 SAARAM</h1>
  <h3>Sign Language & Emotion Recognition System</h3>
  <i>A Comprehensive Mini-Project Submission</i>
</div>

## 📌 Overview
SAARAM is an advanced real-time computer vision application designed to interpret **Indian Sign Language (ISL)** alphabets and simultaneously detect the user's **facial emotions**. 

By bridging the communication gap, SAARAM provides an accessibility tool that not only translates signs into spoken words but also infers the emotional context of the speaker, adjusting the Text-to-Speech (TTS) engine's tone accordingly.

## 🏗️ Architecture

```mermaid
graph LR
    A[📷 Webcam] --> B[MediaPipe Hands]
    A --> C[Face Detection]
    B --> D[CNN A-Z Classifier]
    C --> E[Emotion CNN]
    D --> F[NLP Correction]
    F --> G[🔊 TTS / Translation]
    E --> G
```

## ✨ Key Features
- **🤲 Real-Time Sign Recognition**: Uses MediaPipe for robust hand tracking and a custom CNN trained on thousands of sign images to detect alphabets (A-Z).
- **🎯 Confidence Threshold**: Only accepts predictions above 70% confidence, eliminating false detections and jitter.
- **😊 Emotion Detection**: Uses a CNN trained on FER2013 to identify 7 facial expressions (Happy, Sad, Angry, Neutral, Surprise, Disgust, Fear) with temporal smoothing.
- **🔒 Proximity Filtering**: Only detects the closest face to the camera, ignoring people in the background.
- **📝 Intelligent NLP Module**: Corrects signed abbreviations (e.g., `THNK YU` → `Thank you`) using `pyspellchecker` with a priority dictionary.
- **🗣️ Emotion-Aware TTS**: Reads sentences using ElevenLabs AI voices that match the detected emotion. Falls back to Google TTS.
- **🌐 Multi-Language Translation**: Translate & speak in 12 languages including Malayalam, Hindi, Tamil, Telugu, Bengali, Spanish, and more.
- **📊 FPS Counter**: Real-time performance monitoring displayed on the camera feed.
- **📋 Copy to Clipboard**: One-click copy of recognized text.
- **💻 Modern Dark GUI**: Built with `CustomTkinter`, featuring live camera feed, hand skeleton visualization, confidence meter, and interactive controls.

## 🛠️ Technology Stack
- **Python 3.11** with MediaPipe compatibility shim
- **TensorFlow / Keras** — Sign Language CNN (26 classes) + Emotion CNN (7 classes)
- **OpenCV** — Real-time webcam capture and image processing
- **MediaPipe Tasks API** — Hand skeleton extraction (via compatibility layer)
- **CustomTkinter & Pillow** — Modern dark-themed GUI
- **PySpellChecker** — NLP auto-correction for signed letters
- **ElevenLabs + gTTS** — Emotion-aware and multi-language TTS
- **deep_translator** — Google Translate for 12+ languages

## 📦 Setup & Installation

### 1. Clone the repository
```bash
git clone <repository-url>
cd saaram
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the virtual environment
```bash
# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Download the FER2013 dataset (for emotion model training)
Download from [Kaggle — FER2013](https://www.kaggle.com/datasets/msambare/fer2013) and extract it into the `Fer2013/` directory.

### 6. Configure API keys (optional)
Create a `.env` file in the project root:
```bash
ELEVENLABS_API_KEY=your_api_key_here
```
> If no ElevenLabs key is provided, the app automatically falls back to Google TTS.

## 🚀 How to Run
```bash
# After activating the virtual environment:
python app_gui.py
```
Or use the batch file (Windows):
```bash
run_full_app.bat
```

## 🎮 Controls
| Key / Button | Action |
|:---:|:---|
| **Sign letters** | Hold hand in camera frame |
| **Space** / `Spacebar` | Add space between words |
| **✨ NLP** / `N` | Auto-correct abbreviations |
| **🔊 Speak** / `S` | Read sentence in English |
| **🔊 Translate** / `M` | Translate & speak in selected language |
| **📋 Copy** | Copy sentence to clipboard |
| **⌫ Back** / `B` | Delete last character |
| **🗑 Clear** / `C` | Clear everything |
| **🌐 Dropdown** | Select translation language |
| `ESC` | Exit |

## 📁 Project Structure
```
saaram/
├── app_gui.py              # Main GUI application
├── mediapipe_compat.py      # Compatibility shim for MediaPipe
├── emotion_detector.py      # Face detection + emotion CNN
├── nlp_module.py            # Spell correction for signed letters
├── emotion_tts.py           # ElevenLabs TTS (emotion-aware)
├── ml_translator.py         # Multi-language translation + TTS
├── utils.py                 # Shared utilities (skeleton drawing, bbox)
├── final_pred_full.py       # Standalone OpenCV version
├── data_collection_final.py # Dataset capture tool
├── requirements.txt         # Python dependencies
├── cnn26_model.h5           # Sign language model (A-Z)
├── emotion_model.h5         # Emotion model (FER2013)
├── hand_landmarker.task     # MediaPipe hand model
├── .env                     # API keys (not in git)
├── .gitignore               # Git exclusion rules
└── train/                   # Training scripts & datasets
    ├── train_new_model.py   # Sign language CNN trainer
    └── train_emotion_model.py # Emotion CNN trainer
```

---
*Developed for Mini Project Submission. Built with precision and accessibility in mind.*

