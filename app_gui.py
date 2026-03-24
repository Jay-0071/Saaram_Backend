"""
SAARAM — Sign Language & Emotion Recognition
Modern CustomTkinter GUI for Mini Project Submission
"""
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque, Counter
import threading
import traceback
import time
import queue
import customtkinter as ctk
from PIL import Image, ImageTk

# ─── Local Modules ───
try:
    from nlp_module import nlp_process
    from emotion_tts import speak
except ImportError:
    print("Warning: nlp_module or emotion_tts not found.")
    nlp_process = lambda x: x
    speak = lambda x, y: print(f"SPEAK: {x} ({y})")

try:
    from ml_translator import translate_text, speak_text as speak_translated
except ImportError:
    print("Warning: ml_translator not found.")
    translate_text = lambda text, lang: ""
    speak_translated = lambda text, lang: None

from emotion_detector import EmotionDetector
from utils import get_bbox, draw_hand_skeleton

# ─── CONFIG ───
MODEL_PATH = "cnn26_model.h5"
LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IMG_SIZE = 400
INPUT_SIZE = 400
OFFSET = 15
CONFIDENCE_THRESHOLD = 0.70
PREDICT_EVERY_N = 3  # Only run CNN prediction every N frames (boosts FPS)

# Supported translation languages
LANGUAGES = {
    "Malayalam": "ml", "Hindi": "hi", "Tamil": "ta",
    "Telugu": "te", "Kannada": "kn", "Bengali": "bn",
    "Marathi": "mr", "Gujarati": "gu", "Punjabi": "pa",
    "Urdu": "ur", "French": "fr", "Spanish": "es",
}

# ─── Theme ───
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Premium color palette
ACCENT       = "#7c3aed"
ACCENT_HOVER = "#6d28d9"
ACCENT_LIGHT = "#a78bfa"
CYAN_ACC     = "#06b6d4"
MAGENTA_ACC  = "#ec4899"
GREEN_ACC    = "#10b981"
RED_ACC      = "#ef4444"
YELLOW_ACC   = "#f59e0b"
ORANGE_ACC   = "#f97316"

# Surfaces — deeper, richer tones
BG_DARK      = "#0a0a14"
SURFACE      = "#141425"
SURFACE2     = "#1c1c35"
SURFACE3     = "#262645"
BORDER       = "#2e2e55"
TEXT_PRIMARY  = "#e2e8f0"
TEXT_DIM      = "#7c7ca0"

EMOTION_COLORS = {
    "Happy":    "#fbbf24", "Sad":     "#60a5fa",
    "Angry":    "#f87171", "Neutral": "#a1a1aa",
    "Fear":     "#c084fc", "Surprise":"#fb923c",
    "Disgust":  "#4ade80",
}
EMOTION_EMOJI = {
    "Happy":"😊", "Sad":"😢", "Angry":"😠", "Neutral":"😐",
    "Fear":"😨", "Surprise":"😲", "Disgust":"🤢",
}

# ─── MediaPipe ───
import mediapipe_compat
mp_hands = mediapipe_compat.hands


# ═══════════════════════════════════════════
#  MAIN APP
# ═══════════════════════════════════════════
class SaaramApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("SAARAM — Sign Language & Emotion Recognition")
        self.geometry("1440x900")
        self.minsize(1200, 750)
        self.configure(fg_color=BG_DARK)

        # State
        self.sentence = ""
        self.ml_sentence = ""
        self.last_letter = ""
        self.symbol = ""
        self.confidence = 0.0
        self.emotion = "Neutral"
        self.face_bbox = None
        self.pred_queue = deque(maxlen=20)
        self.emotion_history = deque(maxlen=10)
        self.running = True
        self.speaking = False
        self.speaking_ml = False
        self.skeleton_photo = None
        self.cam_photo = None
        self.target_lang = "ml"
        self.target_lang_name = "Malayalam"
        self._live_pulse = True
        self._status_timer = None
        self._fps = 0.0
        self._frame_time = time.time()
        self._frame_count = 0  # Counter for prediction frame-skipping
        self._predicting = False  # True while background prediction is running
        self._cached_symbol = ""  # Last predicted letter from background thread
        self._cached_hand_bbox = None  # Cached hand bounding box from bg thread
        self._cached_emotion = "Neutral"  # Cached emotion from bg thread
        self._cached_face_bbox = None  # Cached face bbox from bg thread
        self._cached_emo_bar_color = "#a1a1aa"
        self._pending_skeleton_pil = None  # Raw PIL image from bg thread for skeleton
        self._pending_no_hand = False  # Flag from bg thread when no hand detected
        self._skel_photo_ref = None  # Strong ref to skeleton PhotoImage (prevents GC)
        self._cam_photo_ref = None  # Strong ref to camera PhotoImage (prevents GC)

        # Prediction history (rolling window of recent letter predictions)
        self._pred_history = []  # list of (letter, confidence) tuples
        self._PRED_HISTORY_MAX = 14

        # Transcription history (log of actions)
        self._transcript_entries = []

        # Hand detectors (instance-level instead of global)
        self.hands_detector = mp_hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands_detector_crop = mp_hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

        self._load_models()
        self._build_ui()

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._update_frame()
        self._pulse_live()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ─── Models ───
    def _load_models(self):
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print(f"Sign model loaded: {MODEL_PATH}")
        except Exception as e:
            print(f"Error: {e}")
            self.model = None
        self.emotion_detector = EmotionDetector(model_path="emotion_model.h5", skip_frames=5)

    # ─── Pulsing LIVE indicator ───
    def _pulse_live(self):
        if not self.running:
            return
        self._live_pulse = not self._live_pulse
        if self._live_pulse:
            self.live_dot.configure(text_color=GREEN_ACC)
            self.live_text.configure(text_color=GREEN_ACC)
        else:
            self.live_dot.configure(text_color="#064e3b")
            self.live_text.configure(text_color="#064e3b")
        self.after(700, self._pulse_live)

    # ─── UI ───
    def _build_ui(self):
        # ══════════════════════════════════
        #  TITLE BAR
        # ══════════════════════════════════
        title_bar = ctk.CTkFrame(self, fg_color=ACCENT, corner_radius=0, height=56)
        title_bar.pack(fill="x")
        title_bar.pack_propagate(False)

        # Gradient effect: inner stripe
        inner_bar = ctk.CTkFrame(title_bar, fg_color="#6d28d9", corner_radius=0, height=3)
        inner_bar.pack(side="bottom", fill="x")

        ctk.CTkLabel(
            title_bar, text="🤟  SAARAM",
            font=ctk.CTkFont("Segoe UI", 24, "bold"), text_color="white"
        ).pack(side="left", padx=24)

        ctk.CTkLabel(
            title_bar, text="Sign Language & Emotion Recognition",
            font=ctk.CTkFont("Segoe UI", 13), text_color="#ddd0ff"
        ).pack(side="left", padx=8)

        # LIVE indicator (pulsing)
        live_frame = ctk.CTkFrame(title_bar, fg_color="transparent")
        live_frame.pack(side="right", padx=24)

        self.live_dot = ctk.CTkLabel(
            live_frame, text="●",
            font=ctk.CTkFont("Segoe UI", 16, "bold"), text_color=GREEN_ACC)
        self.live_dot.pack(side="left", padx=(0, 4))

        self.live_text = ctk.CTkLabel(
            live_frame, text="LIVE",
            font=ctk.CTkFont("Segoe UI", 12, "bold"), text_color=GREEN_ACC)
        self.live_text.pack(side="left")

        # ══════════════════════════════════
        #  BODY (Camera + Right Panel)
        # ══════════════════════════════════
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=(12, 0))

        # ── LEFT: Camera ──
        left = ctk.CTkFrame(body, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True)

        # Camera header
        cam_hdr = ctk.CTkFrame(left, fg_color="transparent", height=30)
        cam_hdr.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(cam_hdr, text="📷  Camera Feed",
                     font=ctk.CTkFont("Segoe UI", 15, "bold"),
                     text_color=TEXT_PRIMARY).pack(side="left")

        # Legend
        legend = ctk.CTkFrame(cam_hdr, fg_color="transparent")
        legend.pack(side="right")
        ctk.CTkLabel(legend, text="■ Hand", text_color=MAGENTA_ACC,
                     font=ctk.CTkFont("Segoe UI", 11)).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(legend, text="■ Face", text_color=CYAN_ACC,
                     font=ctk.CTkFont("Segoe UI", 11)).pack(side="left")

        # Camera card
        cam_card = ctk.CTkFrame(left, fg_color=SURFACE, corner_radius=14,
                                border_width=1, border_color=BORDER)
        cam_card.pack(fill="both", expand=True)

        self.cam_label = ctk.CTkLabel(cam_card, text="", fg_color=SURFACE)
        self.cam_label.pack(fill="both", expand=True, padx=5, pady=5)

        # ── RIGHT: Info Panels ──
        right = ctk.CTkScrollableFrame(body, fg_color="transparent", width=400)
        right.pack(side="right", fill="y", padx=(16, 0))

        # ── 1. Detected Letter Card ──
        letter_card = self._card(right, "✋  Detected Letter")
        letter_card.pack(fill="x", pady=(0, 10))

        self.letter_display = ctk.CTkLabel(
            letter_card, text="—",
            font=ctk.CTkFont("Consolas", 72, "bold"),
            text_color=GREEN_ACC, height=85
        )
        self.letter_display.pack(fill="x", pady=(4, 2))

        # Confidence
        conf_frame = ctk.CTkFrame(letter_card, fg_color="transparent")
        conf_frame.pack(fill="x", padx=18, pady=(0, 4))
        ctk.CTkLabel(conf_frame, text="Confidence",
                     font=ctk.CTkFont("Segoe UI", 11), text_color=TEXT_DIM
        ).pack(side="left")
        self.conf_pct = ctk.CTkLabel(conf_frame, text="—",
                     font=ctk.CTkFont("Segoe UI", 11, "bold"), text_color=TEXT_DIM
        )
        self.conf_pct.pack(side="right")

        self.conf_bar = ctk.CTkProgressBar(
            letter_card, height=6, corner_radius=3,
            progress_color=GREEN_ACC, fg_color=SURFACE3)
        self.conf_bar.pack(fill="x", padx=18, pady=(0, 8))
        self.conf_bar.set(0)

        # Prediction History Display
        pred_hist_lbl = ctk.CTkLabel(letter_card, text="PREDICTION HISTORY",
            font=ctk.CTkFont("Segoe UI", 9, "bold"), text_color=TEXT_DIM,
            anchor="w")
        pred_hist_lbl.pack(fill="x", padx=18, pady=(4, 2))

        self.pred_history_frame = ctk.CTkFrame(
            letter_card, fg_color="transparent", height=34)
        self.pred_history_frame.pack(fill="x", padx=18, pady=(0, 12))
        self.pred_history_frame.pack_propagate(False)

        # Pre-create pill labels
        self._pred_pill_labels = []
        for i in range(self._PRED_HISTORY_MAX):
            pill = ctk.CTkLabel(
                self.pred_history_frame, text="·", width=24, height=24,
                font=ctk.CTkFont("Consolas", 10, "bold"),
                fg_color=SURFACE3, corner_radius=5,
                text_color=TEXT_DIM)
            pill.pack(side="left", padx=1)
            self._pred_pill_labels.append(pill)

        # ── 2. Emotion Card ──
        emo_card = self._card(right, "😊  Detected Emotion")
        emo_card.pack(fill="x", pady=(0, 10))

        emo_inner = ctk.CTkFrame(emo_card, fg_color="transparent")
        emo_inner.pack(fill="x", padx=18, pady=(8, 14))

        self.emo_emoji = ctk.CTkLabel(
            emo_inner, text="😐", font=ctk.CTkFont(size=48))
        self.emo_emoji.pack(side="left", padx=(0, 14))

        emo_text_frame = ctk.CTkFrame(emo_inner, fg_color="transparent")
        emo_text_frame.pack(side="left", fill="x", expand=True)

        self.emo_name = ctk.CTkLabel(
            emo_text_frame, text="Neutral",
            font=ctk.CTkFont("Segoe UI", 22, "bold"),
            text_color="#a1a1aa", anchor="w")
        self.emo_name.pack(anchor="w")

        self.emo_bar = ctk.CTkProgressBar(
            emo_text_frame, height=6, corner_radius=3,
            progress_color="#a1a1aa", fg_color=SURFACE3)
        self.emo_bar.pack(fill="x", pady=(6, 0))
        self.emo_bar.set(1.0)

        # ── 3. Hand Skeleton Card ──
        skel_card = self._card(right, "🦴  Hand Skeleton")
        skel_card.pack(fill="x", pady=(0, 10))

        skel_frame = ctk.CTkFrame(skel_card, fg_color=SURFACE3,
                                  corner_radius=10, width=160, height=160)
        skel_frame.pack(pady=(8, 12))
        skel_frame.pack_propagate(False)

        self.skeleton_label = ctk.CTkLabel(skel_frame, text="No hand", text_color=TEXT_DIM,
                                           font=ctk.CTkFont("Segoe UI", 11))
        self.skeleton_label.pack(fill="both", expand=True)

        # ── 4. Transcription Log (collapsible dropdown) ──
        self._transcript_open = False

        self.transcript_toggle_btn = ctk.CTkButton(
            right, text="📝  Transcription Log  ▸",
            font=ctk.CTkFont("Segoe UI", 12, "bold"),
            fg_color=SURFACE, hover_color=SURFACE2,
            text_color=TEXT_DIM, anchor="w",
            corner_radius=10, height=36,
            border_width=1, border_color=BORDER,
            command=self._toggle_transcript)
        self.transcript_toggle_btn.pack(fill="x", pady=(0, 4))

        self.transcript_dropdown = ctk.CTkFrame(
            right, fg_color=SURFACE, corner_radius=10,
            border_width=1, border_color=BORDER)
        # Starts hidden

        self.transcript_frame = ctk.CTkScrollableFrame(
            self.transcript_dropdown, fg_color=SURFACE3, corner_radius=6,
            height=100)
        self.transcript_frame.pack(fill="x", padx=8, pady=8)

        self.transcript_empty_label = ctk.CTkLabel(
            self.transcript_frame, text="No entries yet.",
            font=ctk.CTkFont("Segoe UI", 10), text_color=TEXT_DIM)
        self.transcript_empty_label.pack(anchor="w", padx=4, pady=2)

        # ── 5. Sentence Builder Card ──
        sent_card = self._card(right, "💬  Sentence Builder")
        sent_card.pack(fill="x", pady=(0, 10))

        self.sentence_display = ctk.CTkLabel(
            sent_card, text="Start signing letters…",
            font=ctk.CTkFont("Segoe UI", 16),
            text_color=TEXT_DIM, wraplength=370,
            justify="left", anchor="w"
        )
        self.sentence_display.pack(fill="x", padx=18, pady=(8, 4))

        self.ml_sentence_display = ctk.CTkLabel(
            sent_card, text="",
            font=ctk.CTkFont("Segoe UI", 14),
            text_color="#34d399", wraplength=370,
            justify="left", anchor="w"
        )
        self.ml_sentence_display.pack(fill="x", padx=18, pady=(0, 12))

        # ── 5. Language Selector ──
        lang_card = ctk.CTkFrame(right, fg_color=SURFACE, corner_radius=12,
                                 border_width=1, border_color=BORDER)
        lang_card.pack(fill="x", pady=(0, 10))

        lang_inner = ctk.CTkFrame(lang_card, fg_color="transparent")
        lang_inner.pack(fill="x", padx=18, pady=14)

        ctk.CTkLabel(lang_inner, text="🌐  Translate to",
                     font=ctk.CTkFont("Segoe UI", 12, "bold"), text_color=TEXT_DIM
        ).pack(side="left", padx=(0, 10))

        self.lang_dropdown = ctk.CTkOptionMenu(
            lang_inner, values=list(LANGUAGES.keys()),
            font=ctk.CTkFont("Segoe UI", 12),
            fg_color=SURFACE3, button_color=ACCENT,
            button_hover_color=ACCENT_HOVER,
            dropdown_fg_color=SURFACE2,
            dropdown_hover_color=SURFACE3,
            command=self._on_lang_change, width=160, height=34)
        self.lang_dropdown.set("Malayalam")
        self.lang_dropdown.pack(side="right")

        # ══════════════════════════════════
        #  ACTION BUTTONS
        # ══════════════════════════════════

        # Row 1: Speak / Translate / NLP
        btn_row1 = ctk.CTkFrame(right, fg_color="transparent")
        btn_row1.pack(fill="x", pady=(0, 8))

        self.speak_btn = ctk.CTkButton(
            btn_row1, text="🔊  Speak",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER, corner_radius=12,
            height=42, command=self._on_speak)
        self.speak_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.speak_ml_btn = ctk.CTkButton(
            btn_row1, text="🔊  Translate (ML)",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color="#059669", hover_color="#047857", corner_radius=12,
            height=42, command=self._on_speak_ml)
        self.speak_ml_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.nlp_btn = ctk.CTkButton(
            btn_row1, text="✨  AI Correct",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color=CYAN_ACC, hover_color="#0891b2", corner_radius=12,
            text_color="#0f172a", height=42, command=self._on_nlp)
        self.nlp_btn.pack(side="left", fill="x", expand=True)

        # Row 2: Space / Back / Copy / Clear
        btn_row2 = ctk.CTkFrame(right, fg_color="transparent")
        btn_row2.pack(fill="x", pady=(0, 8))

        self.space_btn = ctk.CTkButton(
            btn_row2, text="␣  Space",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color=SURFACE2, hover_color=SURFACE3, corner_radius=12,
            height=42, command=self._on_space)
        self.space_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.back_btn = ctk.CTkButton(
            btn_row2, text="⌫  Back",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color=SURFACE2, hover_color=SURFACE3, corner_radius=12,
            height=42, command=self._on_backspace)
        self.back_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.copy_btn = ctk.CTkButton(
            btn_row2, text="📋  Copy",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color=YELLOW_ACC, hover_color="#d97706", corner_radius=12,
            text_color="#0f172a", height=42, command=self._on_copy)
        self.copy_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.clear_btn = ctk.CTkButton(
            btn_row2, text="🗑  Clear",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            fg_color=RED_ACC, hover_color="#dc2626", corner_radius=12,
            height=42, command=self._on_clear)
        self.clear_btn.pack(side="left", fill="x", expand=True)

        # ══════════════════════════════════
        #  STATUS BAR (bottom)
        # ══════════════════════════════════
        status_bar = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0, height=36)
        status_bar.pack(fill="x", side="bottom")
        status_bar.pack_propagate(False)

        # Shortcuts
        ctk.CTkLabel(
            status_bar,
            text="S speak  •  M translate  •  N nlp  •  Space gap  •  B back  •  C clear  •  ESC exit",
            font=ctk.CTkFont("Segoe UI", 10), text_color=TEXT_DIM
        ).pack(side="left", padx=20)

        # Status message
        self.status_label = ctk.CTkLabel(
            status_bar, text="Ready",
            font=ctk.CTkFont("Segoe UI", 11, "bold"), text_color=GREEN_ACC)
        self.status_label.pack(side="right", padx=20)

        # ── Key bindings ──
        self.bind("<Escape>", lambda e: self._on_close())
        self.bind("s", lambda e: self._on_speak())
        self.bind("m", lambda e: self._on_speak_ml())
        self.bind("c", lambda e: self._on_clear())
        self.bind("<space>", lambda e: self._on_space())
        self.bind("b", lambda e: self._on_backspace())
        self.bind("n", lambda e: self._on_nlp())

    # ─── Card helper ───
    def _card(self, parent, title):
        frame = ctk.CTkFrame(parent, fg_color=SURFACE, corner_radius=14,
                             border_width=1, border_color=BORDER)
        ctk.CTkLabel(
            frame, text=title,
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            text_color=TEXT_DIM, anchor="w"
        ).pack(fill="x", padx=18, pady=(14, 4))
        return frame

    # ─── Status bar toast ───
    def _show_status(self, msg, color=GREEN_ACC, duration=2000):
        """Show a brief toast message in the status bar."""
        if self._status_timer is not None:
            self.after_cancel(self._status_timer)
        self.status_label.configure(text=msg, text_color=color)
        self._status_timer = self.after(
            duration, lambda: self.status_label.configure(text="Ready", text_color=GREEN_ACC))

    # ─── Button flash helper ───
    def _flash_btn(self, btn, flash_text, original_text, flash_color=GREEN_ACC,
                   original_color=None, duration=800):
        """Briefly change a button's text and color, then restore."""
        btn.configure(text=flash_text, fg_color=flash_color)
        self.after(duration, lambda: btn.configure(
            text=original_text,
            fg_color=original_color if original_color else btn.cget("fg_color")))

    # ─── Actions ───
    def _on_speak(self):
        if not self.sentence.strip() or self.speaking:
            if not self.sentence.strip():
                self._show_status("Nothing to speak — sign some letters first", YELLOW_ACC)
            return
        self.speaking = True
        cur_emotion = self.emotion
        emoji = EMOTION_EMOJI.get(cur_emotion, "😐")
        self.speak_btn.configure(text="🔊  Speaking…", state="disabled")
        self._show_status(f"{emoji} Speaking in English ({cur_emotion})…", ACCENT_LIGHT)

        def _t():
            try:
                final = nlp_process(self.sentence.strip())
                self.after(0, lambda: self._add_transcript("🔊 Spoken (EN)", final))
                speak(final, cur_emotion)
            except Exception as e:
                print(f"TTS Error: {e}")
                self.after(0, lambda: self._show_status(f"TTS Error: {e}", RED_ACC))
            finally:
                self.speaking = False
                self.after(0, lambda: self.speak_btn.configure(
                    text="🔊  Speak", state="normal"))
                self.after(0, lambda: self._show_status(
                    f"{emoji} Done — {cur_emotion}", GREEN_ACC))

        threading.Thread(target=_t, daemon=True).start()

    def _on_speak_ml(self):
        if not self.sentence.strip() or self.speaking_ml:
            if not self.sentence.strip():
                self._show_status("Nothing to translate — sign some letters first", YELLOW_ACC)
            return
        self.speaking_ml = True
        lang_code = self.target_lang.upper()
        cur_emotion = self.emotion  # Capture current emotion
        emoji = EMOTION_EMOJI.get(cur_emotion, "😐")
        self.speak_ml_btn.configure(text=f"🔊  Translating ({lang_code})…", state="disabled")
        self._show_status(f"{emoji} Translating to {self.target_lang_name}…", "#34d399")

        def _m():
            try:
                final = nlp_process(self.sentence.strip())
                ml_txt = translate_text(final, self.target_lang)
                self.ml_sentence = ml_txt
                # Show translated text with emotion emoji
                display_txt = f"{emoji} {ml_txt}"
                self.after(0, lambda: self.ml_sentence_display.configure(text=display_txt))
                self.after(0, lambda: self._add_transcript(
                    f"🌐 Translated ({self.target_lang_name})", ml_txt))
                self.after(0, lambda: self.speak_ml_btn.configure(
                    text=f"🔊  Speaking ({lang_code})…"))
                self.after(0, lambda: self._show_status(
                    f"{emoji} Speaking in {self.target_lang_name} ({cur_emotion})…", "#34d399"))

                # Pass emotion for modulated speech
                speak_translated(ml_txt, self.target_lang, cur_emotion)

            except Exception as e:
                print(f"Translation/TTS Error: {e}")
                self.after(0, lambda: self._show_status(f"Error: {e}", RED_ACC))
            finally:
                self.speaking_ml = False
                lang_c = self.target_lang.upper()
                self.after(0, lambda: self.speak_ml_btn.configure(
                    text=f"🔊  Translate ({lang_c})", state="normal"))
                self.after(0, lambda: self._show_status(
                    f"{emoji} Done — {cur_emotion}", GREEN_ACC))

        threading.Thread(target=_m, daemon=True).start()

    def _on_clear(self):
        self.sentence = ""
        self.ml_sentence = ""
        self.last_letter = ""
        self.pred_queue.clear()
        self.sentence_display.configure(
            text="Start signing letters…", text_color=TEXT_DIM)
        self.ml_sentence_display.configure(text="")
        self._flash_btn(self.clear_btn, "✅  Cleared!", "🗑  Clear",
                        flash_color=GREEN_ACC, original_color=RED_ACC)
        self._show_status("Cleared all text", GREEN_ACC)

    def _on_space(self):
        self.sentence += " "
        self.last_letter = ""
        self._update_sentence()
        self._flash_btn(self.space_btn, "✓  Added", "␣  Space",
                        flash_color="#4ade80", original_color=SURFACE2)
        self._show_status("Space added", GREEN_ACC, 1200)

    def _on_backspace(self):
        if self.sentence:
            removed = self.sentence[-1]
            self.sentence = self.sentence[:-1]
            self.last_letter = ""
            self._update_sentence()
            self._flash_btn(self.back_btn, "✓  Deleted", "⌫  Back",
                            flash_color=ORANGE_ACC, original_color=SURFACE2)
            self._show_status(f"Deleted '{removed}'", ORANGE_ACC, 1200)
        else:
            self._show_status("Nothing to delete", TEXT_DIM, 1200)

    def _on_nlp(self):
        if self.sentence.strip():
            try:
                before = self.sentence
                self._add_transcript("📝 Signed", before.strip())
                self.nlp_btn.configure(text="✨  Correcting…", state="disabled")
                self._show_status("✨ AI is correcting your sentence…", ACCENT_LIGHT)

                def _nlp_thread():
                    try:
                        corrected = nlp_process(self.sentence.strip())
                        self.sentence = corrected
                        self.after(0, self._update_sentence)
                        self.after(0, lambda: self._add_transcript("✅ Corrected", corrected))
                        self.after(0, lambda: self._flash_btn(
                            self.nlp_btn, "✅  Done!", "✨  AI Correct",
                            flash_color=GREEN_ACC, original_color=CYAN_ACC))
                        self.after(0, lambda: self._show_status(
                            f"AI corrected: {before.strip()} → {corrected}", CYAN_ACC, 4000))
                    except Exception as e:
                        print(f"NLP Error: {e}")
                        self.after(0, lambda: self._show_status(f"NLP Error: {e}", RED_ACC))
                    finally:
                        self.after(0, lambda: self.nlp_btn.configure(
                            text="✨  AI Correct", state="normal"))

                threading.Thread(target=_nlp_thread, daemon=True).start()
            except Exception as e:
                print(f"NLP Error: {e}")
                self._show_status(f"NLP Error: {e}", RED_ACC)
        else:
            self._show_status("Nothing to correct — sign some letters first", YELLOW_ACC)

    def _on_copy(self):
        """Copy sentence to clipboard with feedback."""
        text = self.sentence.strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self._flash_btn(self.copy_btn, "✅  Copied!", "📋  Copy",
                            flash_color=GREEN_ACC, original_color=YELLOW_ACC)
            self._show_status("Copied to clipboard!", GREEN_ACC)
        else:
            self._show_status("Nothing to copy", YELLOW_ACC)

    def _on_lang_change(self, lang_name):
        """Change the target translation language and update button."""
        self.target_lang = LANGUAGES.get(lang_name, "ml")
        self.target_lang_name = lang_name
        lang_code = self.target_lang.upper()
        self.speak_ml_btn.configure(text=f"🔊  Translate ({lang_code})")
        self._show_status(f"Language set to {lang_name}", ACCENT_LIGHT, 1500)

    def _update_sentence(self):
        if self.sentence:
            self.sentence_display.configure(
                text=self.sentence, text_color=TEXT_PRIMARY)
        else:
            self.sentence_display.configure(
                text="Start signing letters…", text_color=TEXT_DIM)

    # ─── Prediction history ───
    def _update_pred_history(self, letter, confidence):
        """Add a prediction to the rolling history and update UI."""
        self._pred_history.append((letter, confidence))
        if len(self._pred_history) > self._PRED_HISTORY_MAX:
            self._pred_history.pop(0)
        # Update pill labels on main thread
        self.after(0, self._render_pred_pills)

    def _render_pred_pills(self):
        """Refresh the prediction history pill display."""
        for i, pill in enumerate(self._pred_pill_labels):
            if i < len(self._pred_history):
                letter, conf = self._pred_history[i]
                pill.configure(text=letter)
                if conf >= 0.8:
                    pill.configure(fg_color="#064e3b", text_color=GREEN_ACC)
                elif conf >= 0.5:
                    pill.configure(fg_color="#451a03", text_color=YELLOW_ACC)
                else:
                    pill.configure(fg_color="#450a0a", text_color=RED_ACC)
            else:
                pill.configure(text="·", fg_color=SURFACE3, text_color=TEXT_DIM)

    # ─── Transcription log ───
    def _toggle_transcript(self):
        """Toggle the transcript dropdown open/closed."""
        if self._transcript_open:
            self.transcript_dropdown.pack_forget()
            self.transcript_toggle_btn.configure(text="📝  Transcription Log  ▸")
            self._transcript_open = False
        else:
            # Insert dropdown right after the toggle button
            self.transcript_dropdown.pack(fill="x", pady=(0, 6),
                after=self.transcript_toggle_btn)
            self.transcript_toggle_btn.configure(text="📝  Transcription Log  ▾")
            self._transcript_open = True

    def _add_transcript(self, label, text):
        """Add an entry to the transcription log."""
        if not text.strip():
            return
        if hasattr(self, 'transcript_empty_label') and self.transcript_empty_label.winfo_ismapped():
            self.transcript_empty_label.pack_forget()

        timestamp = time.strftime("%H:%M:%S")
        color = GREEN_ACC if "Corrected" in label else (CYAN_ACC if "Spoken" in label else TEXT_DIM)

        entry = ctk.CTkLabel(
            self.transcript_frame,
            text=f"{timestamp}  {label}:  {text}",
            font=ctk.CTkFont("Segoe UI", 9),
            text_color=color, anchor="w",
            wraplength=340, justify="left")
        entry.pack(fill="x", padx=4, pady=1, anchor="w")

        self._transcript_entries.append({"label": label, "text": text, "time": timestamp})

        # Update button badge count
        n = len(self._transcript_entries)
        arrow = "▾" if self._transcript_open else "▸"
        self.transcript_toggle_btn.configure(
            text=f"📝  Transcription Log ({n})  {arrow}")

    # ─── Frame loop ───
    def _update_frame(self):
        if not self.running:
            return

        try:
            ret, frame = self.cap.read()
            if not ret:
                # Webcam recovery: schedule reconnect without blocking the GUI
                self._show_status("📷 Camera disconnected — reconnecting…", RED_ACC, 5000)
                self.cap.release()
                self.cap = cv2.VideoCapture(0)
                self.after(1000, self._update_frame)
                return

            # FPS calculation
            now = time.time()
            dt = now - self._frame_time
            self._frame_time = now
            self._fps = 1.0 / dt if dt > 0 else 0

            frame = cv2.flip(frame, 1)
            h_f, w_f, _ = frame.shape

            # ── Launch background processing if not already running ──
            if not self._predicting:
                self._predicting = True
                frame_copy = frame.copy()
                threading.Thread(
                    target=self._process_frame_bg,
                    args=(frame_copy, w_f, h_f),
                    daemon=True
                ).start()

            # ── Draw cached overlays (from background thread results) ──
            if self._cached_face_bbox:
                fx, fy, fw, fh = self._cached_face_bbox
                cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (212, 180, 6), 2)
                cv2.putText(frame, self._cached_emotion, (fx, fy-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (212, 180, 6), 2)

            if self._cached_hand_bbox:
                hx, hy, hw, hh = self._cached_hand_bbox
                cv2.rectangle(frame, (hx, hy), (hx+hw, hy+hh), (180, 114, 244), 2)

            self.symbol = self._cached_symbol

            # ── Update UI with cached results (lightweight) ──
            self.emo_name.configure(text=self._cached_emotion, text_color=self._cached_emo_bar_color)
            self.emo_emoji.configure(text=EMOTION_EMOJI.get(self._cached_emotion, "😐"))
            self.emo_bar.configure(progress_color=self._cached_emo_bar_color)

            # Skeleton display — create PhotoImage on main thread from cached PIL
            if self._pending_skeleton_pil is not None:
                pil = self._pending_skeleton_pil
                self._pending_skeleton_pil = None
                self._skel_photo_ref = ImageTk.PhotoImage(pil)
                self.skeleton_label.configure(image=self._skel_photo_ref, text="")
            elif self._pending_no_hand:
                self._pending_no_hand = False
                self.skeleton_label.configure(image="", text="No hand")

            # Letter display + confidence bar
            if self.symbol:
                self.letter_display.configure(text=self.symbol, text_color=GREEN_ACC)
                self.conf_bar.set(self.confidence)
                self.conf_pct.configure(text=f"{int(self.confidence*100)}%")
                if self.confidence > 0.85:
                    self.conf_bar.configure(progress_color=GREEN_ACC)
                    self.conf_pct.configure(text_color=GREEN_ACC)
                elif self.confidence > 0.7:
                    self.conf_bar.configure(progress_color=YELLOW_ACC)
                    self.conf_pct.configure(text_color=YELLOW_ACC)
                else:
                    self.conf_bar.configure(progress_color=RED_ACC)
                    self.conf_pct.configure(text_color=RED_ACC)
            else:
                self.letter_display.configure(text="—", text_color=TEXT_DIM)
                self.conf_bar.set(0)
                self.conf_pct.configure(text="—", text_color=TEXT_DIM)

            # FPS overlay
            cv2.putText(frame, f"{self._fps:.0f} FPS", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Camera display — use ImageTk.PhotoImage (stable, no GC crash)
            disp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lw = self.cam_label.winfo_width()
            lh = self.cam_label.winfo_height()
            if lw > 10 and lh > 10:
                sc = min(lw / w_f, lh / h_f)
                disp = cv2.resize(disp, (int(w_f * sc), int(h_f * sc)))

            pil_img = Image.fromarray(disp)
            self._cam_photo_ref = ImageTk.PhotoImage(pil_img)
            self.cam_label.configure(image=self._cam_photo_ref, text="")

        except Exception as e:
            print(f"Frame update error (recovered): {e}")

        # ALWAYS reschedule — never let the loop die
        self.after(5, self._update_frame)

    def _process_frame_bg(self, frame, w_f, h_f):
        """Run ALL heavy processing in a background thread:
        hand detection, emotion detection, skeleton drawing, CNN prediction."""
        try:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── Emotion detection (heavy — uses face detection + CNN) ──
            raw_emotion, face_bbox = self.emotion_detector.detect(img_rgb, frame)
            self.emotion_history.append(raw_emotion)
            emotion_counts = Counter(self.emotion_history)
            self.emotion = emotion_counts.most_common(1)[0][0]
            self._cached_emotion = self.emotion
            self._cached_face_bbox = face_bbox
            self._cached_emo_bar_color = EMOTION_COLORS.get(self.emotion, "#a1a1aa")

            # ── Hand detection (heavy — MediaPipe) ──
            results = self.hands_detector.process(img_rgb)

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                x, y, w, h = get_bbox(hand_lms.landmark, w_f, h_f)
                self._cached_hand_bbox = (x, y, w, h)

                # Crop for prediction
                y1 = max(0, y - OFFSET); y2 = min(h_f, y + h + OFFSET)
                x1 = max(0, x - OFFSET); x2 = min(w_f, x + w + OFFSET)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    self._run_prediction(crop, w, h)
            else:
                self._cached_hand_bbox = None
                self._cached_symbol = ""
                self._pending_no_hand = True
        except Exception as e:
            print(f"Background processing error: {e}")
        finally:
            self._predicting = False

    def _run_prediction(self, crop, hand_w, hand_h):
        """Run the CNN prediction pipeline (called from background thread)."""
        try:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            hc, wc, _ = crop_rgb.shape
            res_c = self.hands_detector_crop.process(crop_rgb)

            if res_c.multi_hand_landmarks:
                lms = res_c.multi_hand_landmarks[0]
                ox = ((IMG_SIZE - hand_w) // 2) - 15
                oy = ((IMG_SIZE - hand_h) // 2) - 15

                white = draw_hand_skeleton(
                    lms.landmark, wc, hc,
                    canvas_size=IMG_SIZE, offset_x=ox, offset_y=oy)

                # Store raw PIL image — CTkImage will be created on main thread
                skel_s = cv2.resize(white, (160, 160))
                skel_rgb = cv2.cvtColor(skel_s, cv2.COLOR_BGR2RGB)
                self._pending_skeleton_pil = Image.fromarray(skel_rgb)

                # CNN prediction
                img_r = cv2.resize(white, (INPUT_SIZE, INPUT_SIZE))
                pred = self.model.predict(
                    img_r.reshape(1, INPUT_SIZE, INPUT_SIZE, 3), verbose=0)
                self.confidence = float(np.max(pred))
                predicted_letter = LABELS[np.argmax(pred)]

                if self.confidence >= CONFIDENCE_THRESHOLD:
                    self._cached_symbol = predicted_letter
                    self._update_pred_history(predicted_letter, self.confidence)
                    self.pred_queue.append(predicted_letter)
                    if self.pred_queue.count(predicted_letter) > 12:
                        if predicted_letter != self.last_letter:
                            self.sentence += predicted_letter
                            self.last_letter = predicted_letter
                            self.after(0, self._update_sentence)
                else:
                    self._cached_symbol = ""
        except Exception as e:
            print(f"Prediction error: {e}")

    # ─── Cleanup ───
    def _on_close(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.emotion_detector.release()
        self.destroy()


if __name__ == "__main__":
    app = SaaramApp()
    app.mainloop()
