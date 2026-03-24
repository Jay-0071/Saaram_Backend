"""
NLP Module for SAARAM
Corrects signed letter sequences into meaningful sentences.
Uses Google Gemini AI for intelligent correction, with pyspellchecker as fallback.
"""
import os
from spellchecker import SpellChecker

# ─── Gemini AI Setup ───
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_gemini_model = None
_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if _GEMINI_API_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=_GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel("gemini-2.0-flash")
        print("✅ Gemini NLP engine loaded (gemini-2.0-flash)")
    except Exception as e:
        print(f"Warning: Could not initialize Gemini: {e}")
        print("Falling back to spell-checker NLP.")
else:
    print("ℹ️  GEMINI_API_KEY not set. Using spell-checker NLP fallback.")

# ─── Gemini-powered correction ───
_GEMINI_SYSTEM_PROMPT = """You are correcting text produced by a sign language recognition system.
The input is a sequence of letters signed one-by-one (A-Z), possibly with spaces as word breaks.
The letters may have errors because hand signs can be confused by the CNN.

Your job:
1. Reconstruct the most likely intended English sentence from the noisy letter sequence.
2. Fix spelling errors, add proper grammar, and make it a natural sentence.
3. Capitalize properly and add punctuation.
4. ONLY output the corrected sentence. No explanations, no quotes, no extra text.

Examples:
Input: "HELO HW R U" → Output: "Hello, how are you?"
Input: "I M HNGRY" → Output: "I am hungry."
Input: "THNK YU" → Output: "Thank you."
Input: "GD MRNG" → Output: "Good morning."
Input: "WATERPLZ" → Output: "Water please."
"""


def _correct_with_gemini(text):
    """Use Gemini AI to intelligently correct sign language letter sequences."""
    if not _gemini_model:
        return None
    try:
        response = _gemini_model.generate_content(
            f"{_GEMINI_SYSTEM_PROMPT}\n\nInput: \"{text}\"\nOutput:",
            generation_config={"max_output_tokens": 200, "temperature": 0.2}
        )
        result = response.text.strip()
        # Clean up any quotes the model might add
        if result.startswith('"') and result.endswith('"'):
            result = result[1:-1]
        if result.startswith("'") and result.endswith("'"):
            result = result[1:-1]
        return result
    except Exception as e:
        print(f"Gemini NLP error: {e}")
        return None


# ─── Fallback: Spell-checker based correction ───
spell = SpellChecker()

# Priority corrections: common misspellings from sign language letter-by-letter input
# These override the spell checker when a match is found
PRIORITY_CORRECTIONS = {
    # Greetings
    'helo':   'hello',
    'hllo':   'hello',
    'hell':   'hello',
    'helllo': 'hello',
    'hi':     'hi',
    'hii':    'hi',
    'by':     'bye',
    'byee':   'bye',
    'gudby':  'goodbye',
    'godby':  'goodbye',
    
    # Common words
    'thnk':   'thank',
    'thnks':  'thanks',
    'thanku': 'thank you',
    'thnku':  'thank you',
    'yu':     'you',
    'yuu':    'you',
    'yr':     'your',
    'plese':  'please',
    'plz':    'please',
    'pls':    'please',
    'hlp':    'help',
    'sory':   'sorry',
    'srry':   'sorry',
    'srory':  'sorry',
    
    # Basics
    'gud':    'good',
    'gd':     'good',
    'bd':     'bad',
    'ys':     'yes',
    'yess':   'yes',
    'n':      'no',
    'noo':    'no',
    'ok':     'ok',
    'oky':    'okay',
    'okk':    'ok',
    
    # Food & drink
    'watr':   'water',
    'wter':   'water',
    'fod':    'food',
    'fd':     'food',
    'hungr':  'hungry',
    'hngry':  'hungry',
    'thrst':  'thirsty',
    'thrsty': 'thirsty',
    'eet':    'eat',
    'drnk':   'drink',
    
    # Emotions
    'hppy':   'happy',
    'hpy':    'happy',
    'hapy':   'happy',
    'sd':     'sad',
    'angr':   'angry',
    'angri':  'angry',
    
    # Pronouns & common
    'i':      'i',
    'im':     "i'm",
    'iam':    "i am",
    'u':      'you',
    'ur':     'your',
    'my':     'my',
    'me':     'me',
    'we':     'we',
    'thy':    'they',
    'thir':   'their',
    
    # Verbs
    'wnt':    'want',
    'ned':    'need',
    'lke':    'like',
    'lv':     'love',
    'luv':    'love',
    'lve':    'love',
    'gt':     'go',
    'cm':     'come',
    'slp':    'sleep',
    
    # Time/place
    'hom':    'home',
    'hme':    'home',
    'scol':   'school',
    'scool':  'school',
    'skol':   'school',
    'frnd':   'friend',
    'frend':  'friend',
    'mrnng':  'morning',
    'mrning': 'morning',
    'moring': 'morning',
    'nght':   'night',
    'nite':   'night',
    'tday':   'today',
    
    # Questions
    'hw':     'how',
    'wht':    'what',
    'whr':    'where',
    'whn':    'when',
    'wh':     'who',
    'ar':     'are',
    'r':      'are',
    'iz':     'is',
    'ws':     'was',
    'cn':     'can',
    'wl':     'will',
    'nt':     'not',
    'dnt':    "don't",
    'cnt':    "can't",
    'wont':   "won't",
    
    # Names / misc
    'nam':    'name',
    'nme':    'name',
}

# Load extra words into spellchecker dictionary
spell.word_frequency.load_words(list(set(PRIORITY_CORRECTIONS.values())))
spell.word_frequency.load_words([
    'hi', 'hello', 'bye', 'thanks', 'thank', 'please', 'help',
    'yes', 'no', 'ok', 'okay', 'sorry', 'good', 'bad',
    'food', 'water', 'hungry', 'thirsty', 'happy', 'sad',
    'name', 'my', 'your', 'me', 'you', 'we', 'they',
    'want', 'need', 'like', 'love', 'go', 'come',
    'eat', 'drink', 'sleep', 'home', 'school', 'friend',
    'morning', 'night', 'how', 'what', 'where', 'when', 'who',
    'are', 'is', 'am', 'was', 'can', 'will', 'do', 'did',
])


def _correct_word(word):
    """Correct a single word using priority dict then spellchecker."""
    w = word.lower().strip()
    if not w:
        return ""
    
    # 1. Check priority dictionary first
    if w in PRIORITY_CORRECTIONS:
        return PRIORITY_CORRECTIONS[w]
    
    # 2. If word is already correct, keep it
    if w in spell:
        return w
    
    # 3. Use spell checker
    candidates = spell.candidates(w)
    if candidates:
        best = spell.correction(w)
        return best if best else w
    
    return w


def _correct_with_spellchecker(text):
    """Fallback: correct using priority dictionary + pyspellchecker."""
    words = text.split()
    corrected = [_correct_word(w) for w in words if w]

    result = " ".join(corrected)
    
    # Capitalize first letter and 'i'
    if result:
        result = result[0].upper() + result[1:]
        # Capitalize standalone 'i'
        result = result.replace(' i ', ' I ')
        result = result.replace(' i\'', ' I\'')
        if result.startswith('i '):
            result = 'I' + result[1:]
    
    # Add period
    if result and result[-1] not in '.!?':
        result += '.'

    return result


def nlp_process(text):
    """Correct signed letter sequences into a proper sentence.
    
    Uses Gemini AI if available, falls back to spell-checker.
    
    Example: "HELO HOW AR YU" → "Hello, how are you?"
    """
    text = text.strip().lower()
    if not text:
        return ""

    # Try Gemini first (much smarter sentence reconstruction)
    gemini_result = _correct_with_gemini(text)
    if gemini_result:
        return gemini_result

    # Fallback to spell-checker
    return _correct_with_spellchecker(text)
