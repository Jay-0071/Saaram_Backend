"""
Multi-Language Translation & Speech Module for SAARAM
Translates English text to any supported language and plays it aloud.
Supports emotion-modulated speech via ElevenLabs with gTTS fallback.
"""
import os
import time
import threading
from deep_translator import GoogleTranslator
from gtts import gTTS
import pygame

# Initialize pygame mixer for audio playback
try:
    if not pygame.mixer.get_init():
        pygame.mixer.init()
except Exception:
    pass

# ─── ElevenLabs setup (shared with emotion_tts.py) ───
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_EL_API_KEY = os.environ.get("ELEVENLABS_API_KEY")
_el_client = None
if _EL_API_KEY:
    try:
        from elevenlabs.client import ElevenLabs
        _el_client = ElevenLabs(api_key=_EL_API_KEY)
    except ImportError:
        print("Warning: elevenlabs package not installed for translated TTS.")

# Map emotions to ElevenLabs voice IDs (same mapping as emotion_tts.py)
_VOICE_IDS = {
    "Happy":    "EXAVITQu4vr4xnSDxMaL",  # Bella (Soft, bright)
    "Sad":      "21m00Tcm4TlvDq8ikWAM",  # Rachel (Calm)
    "Angry":    "pNInz6obpgDQGcFmaJgB",  # Adam (Deep, strong)
    "Neutral":  "ErXwobaYiN019PkySvjV",  # Antoni (Professional)
    "Fear":     "21m00Tcm4TlvDq8ikWAM",  # Rachel
    "Surprise": "EXAVITQu4vr4xnSDxMaL",  # Bella
    "Disgust":  "pNInz6obpgDQGcFmaJgB",  # Adam
}

# Emotion emojis for display/prefix
EMOTION_EMOJI = {
    "Happy": "😊", "Sad": "😢", "Angry": "😠", "Neutral": "😐",
    "Fear": "😨", "Surprise": "😲", "Disgust": "🤢",
}


def translate_text(text, target_lang="ml"):
    """Translates English text to the target language.

    Args:
        text: English text to translate.
        target_lang: Target language code (e.g. 'ml', 'hi', 'ta').

    Returns:
        Translated text string, or error message on failure.
    """
    if not text or not text.strip():
        return ""
    try:
        translated = GoogleTranslator(source='en', target=target_lang).translate(text)
        return translated
    except Exception as e:
        print(f"Translation Error: {e}")
        return f"(Translation Failed: {e})"


def speak_text(text, lang="ml", emotion="Neutral"):
    """Speaks the given text with emotion modulation.

    Uses ElevenLabs multilingual v2 for emotion-modulated speech first,
    falls back to gTTS if unavailable or on error.

    Args:
        text: Text to speak (in the target language).
        lang: Language code for TTS.
        emotion: Detected emotion for voice modulation.
    """
    if not text or not text.strip():
        return

    # Try ElevenLabs first (supports multilingual + emotion)
    if _el_client:
        try:
            voice_id = _VOICE_IDS.get(emotion, _VOICE_IDS["Neutral"])
            audio_generator = _el_client.text_to_speech.convert(
                voice_id=voice_id,
                text=text,
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )

            filename = f"temp_tr_el_{int(time.time() * 1000)}.mp3"
            with open(filename, "wb") as f:
                for chunk in audio_generator:
                    f.write(chunk)

            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.music.unload()

            try:
                os.remove(filename)
            except Exception:
                pass
            return  # Success — skip gTTS fallback
        except Exception as e:
            print(f"ElevenLabs translated TTS error: {e}. Falling back to gTTS...")

    # Fallback to gTTS (no emotion modulation but reliable)
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        filename = f"temp_tr_{int(time.time() * 1000)}.mp3"
        tts.save(filename)

        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

        pygame.mixer.music.unload()

        try:
            os.remove(filename)
        except Exception:
            pass
    except Exception as e:
        print(f"gTTS Error: {e}")


def translate_and_speak(text, target_lang="ml", emotion="Neutral", blocking=True):
    """Translate English text and speak it aloud with emotion.

    Args:
        text: English text to translate and speak.
        target_lang: Target language code.
        emotion: Detected emotion for voice modulation.
        blocking: If True, blocks until speech finishes. If False, runs in a thread.

    Returns:
        Translated text string.
    """
    translated = translate_text(text, target_lang)
    if not translated:
        return ""

    if blocking:
        speak_text(translated, target_lang, emotion)
    else:
        threading.Thread(
            target=speak_text,
            args=(translated, target_lang, emotion),
            daemon=True
        ).start()

    return translated


# Backward compatibility aliases
translate_to_malayalam = lambda text: translate_text(text, "ml")
speak_malayalam = lambda text_ml: threading.Thread(
    target=speak_text, args=(text_ml, "ml"), daemon=True).start() if text_ml else None


if __name__ == "__main__":
    # Test emotion-modulated translated speech
    ml_text = translate_text("Hello, how are you?", "ml")
    print("Malayalam:", ml_text)
    speak_text(ml_text, "ml", "Happy")
    time.sleep(3)
