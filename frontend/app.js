/*
  SAARAM App — Enhanced Interactive Controls
  Features: WebSocket prediction, confidence display, prediction history,
  live transcription panel, word suggestions, and smooth animations.
*/

// ── DOM Elements ──
const video = document.getElementById('videoElement');
const canvas = document.getElementById('canvasElement');
const ctx = canvas.getContext('2d');
const skeletonOverlay = document.getElementById('skeletonOverlay');

const fpsDisplay = document.getElementById('fpsDisplay');
const connText = document.getElementById('connText');
const connDot = document.getElementById('connDot');
const detectedLetterEl = document.getElementById('detectedLetter');
const confValue = document.getElementById('confValue');
const confFill = document.getElementById('confFill');
const predHistory = document.getElementById('predHistory');
const emotionEmoji = document.getElementById('emotionEmoji');
const emotionName = document.getElementById('emotionName');
const hudEmotion = document.getElementById('hudEmotion');
const sentenceDisplay = document.getElementById('sentenceDisplay');
const statusMessage = document.getElementById('statusMessage');
const suggestionsBar = document.getElementById('suggestionsBar');
const transcriptScroll = document.getElementById('transcriptScroll');
const transcriptEmpty = document.getElementById('transcriptEmpty');

// ── State ──
let ws = null;
let isConnected = false;
let frameCount = 0;
let fpsInterval = setInterval(updateFPS, 1000);
let currentSentence = "";
let currentEmotion = "Neutral";
let lastLetter = "";
let lastLetterTime = 0;
let skeletonHideTimer = null;
const SKELETON_HOLD_MS = 500;

// Prediction history (rolling window)
const HISTORY_SIZE = 12;
let predictionHistory = [];

// Transcription log
let transcriptEntries = [];

const EMOTION_EMOJI = {
    "Happy": "😊", "Sad": "😢", "Angry": "😠", "Neutral": "😐",
    "Fear": "😨", "Surprise": "😲", "Disgust": "🤢"
};

// Common word suggestions based on current partial input
const WORD_BANK = [
    'hello', 'hi', 'bye', 'yes', 'no', 'please', 'thank', 'thanks',
    'help', 'sorry', 'good', 'bad', 'food', 'water', 'hungry', 'happy',
    'sad', 'angry', 'name', 'home', 'school', 'friend', 'morning', 'night',
    'how', 'what', 'where', 'when', 'want', 'need', 'like', 'love', 'okay',
    'you', 'are', 'today', 'come', 'go', 'eat', 'drink', 'sleep', 'family',
    'mother', 'father', 'brother', 'sister', 'teacher', 'doctor', 'pain',
    'hospital', 'medicine', 'phone', 'money', 'time', 'work', 'play',
];

// ── Utility Functions ──
function showStatus(msg, color = "var(--text-muted)") {
    statusMessage.textContent = msg;
    statusMessage.style.color = color;
}

function getTimeString() {
    const now = new Date();
    return now.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

// ── Camera Init ──
async function initCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: "user" }
        });
        video.srcObject = stream;
        video.onloadedmetadata = () => {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            connectWebSocket();
        };
    } catch (err) {
        console.error("Camera access denied:", err);
        showStatus("Camera access denied. Please allow camera permissions.", "var(--red)");
        connText.textContent = "Camera Error";
        connDot.style.background = "var(--red)";
    }
}

// ── WebSocket ──
function connectWebSocket() {
    const wsUrl = `ws://${window.location.host}/ws/predict`;
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        isConnected = true;
        connText.textContent = "Connected";
        connDot.style.background = "var(--green)";
        showStatus("Connected to server. Start signing!", "var(--green)");
        requestAnimationFrame(sendFrame);
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handlePrediction(data);
        frameCount++;
        if (isConnected) {
            requestAnimationFrame(sendFrame);
        }
    };

    ws.onclose = () => {
        isConnected = false;
        connText.textContent = "Disconnected";
        connDot.style.background = "var(--red)";
        showStatus("Lost connection. Retrying in 3s...", "var(--yellow)");
        setTimeout(connectWebSocket, 3000);
    };

    ws.onerror = (err) => {
        console.error("WebSocket error:", err);
    };
}

// ── Frame Sending ──
function sendFrame() {
    if (!isConnected || ws.readyState !== WebSocket.OPEN) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    drawOverlays();
    const base64Image = canvas.toDataURL('image/jpeg', 0.6);
    ws.send(base64Image);
}

// ── Overlay Drawing ──
let latestBbox = null;
let latestLandmarks = null;
let latestEmotionLabel = "Neutral";

function drawOverlays() {
    const HAND_CONNECTIONS = [
        [0, 1], [1, 2], [2, 3], [3, 4],
        [5, 6], [6, 7], [7, 8],
        [9, 10], [10, 11], [11, 12],
        [13, 14], [14, 15], [15, 16],
        [17, 18], [18, 19], [19, 20],
        [5, 9], [9, 13], [13, 17],
        [0, 5], [0, 17]
    ];

    const w = canvas.width;
    const h = canvas.height;

    // Face bounding box
    if (latestBbox) {
        const [x, y, bw, bh] = latestBbox;
        ctx.strokeStyle = "rgba(124, 58, 237, 0.75)";
        ctx.lineWidth = 2;
        // Draw rounded-ish rectangle with corner marks
        const cornerLen = 12;
        // Top-left
        ctx.beginPath();
        ctx.moveTo(x, y + cornerLen); ctx.lineTo(x, y); ctx.lineTo(x + cornerLen, y);
        ctx.stroke();
        // Top-right
        ctx.beginPath();
        ctx.moveTo(x + bw - cornerLen, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + cornerLen);
        ctx.stroke();
        // Bottom-left
        ctx.beginPath();
        ctx.moveTo(x, y + bh - cornerLen); ctx.lineTo(x, y + bh); ctx.lineTo(x + cornerLen, y + bh);
        ctx.stroke();
        // Bottom-right
        ctx.beginPath();
        ctx.moveTo(x + bw - cornerLen, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - cornerLen);
        ctx.stroke();
    }

    // Hand skeleton
    if (latestLandmarks) {
        const pts = latestLandmarks.map(lm => ({ x: lm.x * w, y: lm.y * h }));
        // Glow effect
        ctx.strokeStyle = "rgba(16, 185, 129, 0.35)";
        ctx.lineWidth = 6;
        for (const [a, b] of HAND_CONNECTIONS) {
            ctx.beginPath();
            ctx.moveTo(pts[a].x, pts[a].y);
            ctx.lineTo(pts[b].x, pts[b].y);
            ctx.stroke();
        }
        // Main lines
        ctx.strokeStyle = "rgba(52, 211, 153, 0.9)";
        ctx.lineWidth = 2.5;
        for (const [a, b] of HAND_CONNECTIONS) {
            ctx.beginPath();
            ctx.moveTo(pts[a].x, pts[a].y);
            ctx.lineTo(pts[b].x, pts[b].y);
            ctx.stroke();
        }
        // Joints
        for (const pt of pts) {
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 3.5, 0, 2 * Math.PI);
            ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
            ctx.fill();
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 2, 0, 2 * Math.PI);
            ctx.fillStyle = "rgba(239, 68, 68, 0.95)";
            ctx.fill();
        }
    }
}

// ── Prediction Handler ──
function handlePrediction(data) {
    latestBbox = data.face_bbox;
    latestLandmarks = data.hand_landmarks;
    latestEmotionLabel = data.emotion || "Neutral";

    // Update emotion
    currentEmotion = data.emotion || "Neutral";
    const emoji = EMOTION_EMOJI[currentEmotion] || "😐";
    emotionEmoji.textContent = emoji;
    emotionName.textContent = currentEmotion;
    hudEmotion.textContent = `${emoji} ${currentEmotion}`;

    // Update confidence
    const confidence = data.confidence || 0;
    const confPercent = Math.round(confidence * 100);
    confValue.textContent = `${confPercent}%`;
    confFill.style.width = `${confPercent}%`;

    // Color the confidence bar based on level
    if (confPercent >= 80) {
        confFill.style.background = "linear-gradient(90deg, var(--green), #34d399)";
    } else if (confPercent >= 50) {
        confFill.style.background = "linear-gradient(90deg, var(--yellow), #fbbf24)";
    } else {
        confFill.style.background = "linear-gradient(90deg, var(--red), #f87171)";
    }

    // Update sign detection
    const letter = data.letter;
    if (letter) {
        detectedLetterEl.textContent = letter;
        detectedLetterEl.classList.add('detected');

        // Add to prediction history
        addToPredHistory(letter, confidence);

        // Debounce appending to sentence
        const now = Date.now();
        if (letter !== lastLetter) {
            lastLetter = letter;
            lastLetterTime = now;
        } else if (now - lastLetterTime > 800) {
            currentSentence += letter;
            updateSentenceDisplay();
            updateSuggestions();
            lastLetterTime = now + 600;

            // Ripple animation
            detectedLetterEl.style.transform = "scale(1.25)";
            setTimeout(() => { detectedLetterEl.style.transform = "scale(1)"; }, 150);
        }
    } else {
        detectedLetterEl.textContent = "—";
        detectedLetterEl.classList.remove('detected');
        confValue.textContent = "0%";
        confFill.style.width = "0%";
        lastLetter = "";
    }

    // Skeleton thumbnail
    if (data.skeleton) {
        if (skeletonHideTimer) {
            clearTimeout(skeletonHideTimer);
            skeletonHideTimer = null;
        }
        skeletonOverlay.src = data.skeleton;
        skeletonOverlay.style.display = "block";
        skeletonOverlay.style.opacity = "1";
    } else {
        if (!skeletonHideTimer) {
            skeletonHideTimer = setTimeout(() => {
                skeletonOverlay.style.opacity = "0";
                setTimeout(() => { skeletonOverlay.style.display = "none"; }, 200);
                skeletonHideTimer = null;
            }, SKELETON_HOLD_MS);
        }
    }
}

// ── Prediction History ──
function addToPredHistory(letter, confidence) {
    predictionHistory.push({ letter, confidence });
    if (predictionHistory.length > HISTORY_SIZE) {
        predictionHistory.shift();
    }
    renderPredHistory();
}

function renderPredHistory() {
    predHistory.innerHTML = '';
    for (let i = 0; i < HISTORY_SIZE; i++) {
        const pill = document.createElement('div');
        pill.className = 'pred-pill';
        if (i < predictionHistory.length) {
            const entry = predictionHistory[i];
            pill.textContent = entry.letter;
            if (entry.confidence >= 0.8) {
                pill.classList.add('high');
            } else if (entry.confidence >= 0.5) {
                pill.classList.add('medium');
            } else {
                pill.classList.add('low');
            }
        } else {
            pill.classList.add('empty');
            pill.textContent = '·';
        }
        predHistory.appendChild(pill);
    }
}

// ── Word Suggestions ──
function updateSuggestions() {
    suggestionsBar.innerHTML = '';
    // Get the current partial word (last word being typed)
    const words = currentSentence.split(' ');
    const partial = (words[words.length - 1] || '').toLowerCase();

    if (partial.length < 1) return;

    const matches = WORD_BANK
        .filter(w => w.startsWith(partial) && w !== partial)
        .slice(0, 6);

    matches.forEach(word => {
        const chip = document.createElement('button');
        chip.className = 'suggestion-chip';
        chip.textContent = word;
        chip.onclick = () => {
            // Replace the partial word with the suggestion
            words[words.length - 1] = word.toUpperCase();
            currentSentence = words.join(' ') + ' ';
            updateSentenceDisplay();
            suggestionsBar.innerHTML = '';
        };
        suggestionsBar.appendChild(chip);
    });
}

// ── FPS Counter ──
function updateFPS() {
    fpsDisplay.textContent = frameCount;
    frameCount = 0;
}

// ── Sentence Display ──
function updateSentenceDisplay() {
    sentenceDisplay.innerHTML = currentSentence + '<span class="sentence-cursor"></span>';
}

// ── Text Controls ──
function addSpace() {
    currentSentence += " ";
    updateSentenceDisplay();
    suggestionsBar.innerHTML = '';
}

function backspace() {
    currentSentence = currentSentence.slice(0, -1);
    updateSentenceDisplay();
    updateSuggestions();
}

function clearText() {
    currentSentence = "";
    lastLetter = "";
    updateSentenceDisplay();
    suggestionsBar.innerHTML = '';
}

// ── Transcription Panel ──
function addTranscriptEntry(type, text, emotion) {
    if (transcriptEmpty) {
        transcriptEmpty.style.display = 'none';
    }

    const entry = document.createElement('div');
    entry.className = `transcript-msg ${type}`;

    const dotColor = type === 'raw' ? 'var(--accent)' :
        type === 'corrected' ? 'var(--green)' : 'var(--cyan)';

    const typeLabel = type === 'raw' ? 'Signed' :
        type === 'corrected' ? 'AI Corrected' : 'Spoken';

    entry.innerHTML = `
        <div class="msg-meta">
            <span class="msg-type-dot" style="background:${dotColor}"></span>
            <span>${typeLabel}</span>
            <span style="margin-left:auto">${getTimeString()}</span>
        </div>
        <div class="msg-text">${text}</div>
        <div class="msg-emotion">${EMOTION_EMOJI[emotion] || '😐'} ${emotion}</div>
    `;

    transcriptScroll.appendChild(entry);
    transcriptScroll.scrollTop = transcriptScroll.scrollHeight;

    transcriptEntries.push({ type, text, emotion, time: getTimeString() });
}

// ── API Calls ──
async function runNLP() {
    if (!currentSentence.trim()) {
        showStatus("Nothing to correct.", "var(--yellow)");
        return;
    }

    // Log the raw input
    addTranscriptEntry('raw', currentSentence, currentEmotion);

    showStatus("✨ AI is correcting your sentence...", "var(--accent-light)");
    try {
        const res = await fetch("/api/nlp", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sentence: currentSentence })
        });
        const data = await res.json();
        currentSentence = data.corrected;
        updateSentenceDisplay();

        // Log the corrected result
        addTranscriptEntry('corrected', data.corrected, currentEmotion);

        showStatus("✨ Sentence corrected by AI!", "var(--green)");
    } catch (err) {
        console.error(err);
        showStatus("NLP Error.", "var(--red)");
    }
}

async function playAudio(url) {
    const player = document.getElementById("audioPlayer");
    player.src = url + "?t=" + Date.now();
    await player.play();
}

async function speakEnglish() {
    if (!currentSentence.trim()) {
        showStatus("Nothing to speak.", "var(--yellow)");
        return;
    }
    const emoji = EMOTION_EMOJI[currentEmotion] || "😐";
    showStatus(`🔊 ${emoji} Generating speech (${currentEmotion})...`, "#60a5fa");

    try {
        const res = await fetch("/api/tts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: currentSentence, lang: "en", emotion: currentEmotion })
        });
        const data = await res.json();

        if (data.audio_url) {
            addTranscriptEntry('spoken', currentSentence, currentEmotion);
            await playAudio(data.audio_url);
            showStatus("✅ Done speaking.", "var(--green)");
        }
    } catch (err) {
        console.error(err);
        showStatus("TTS Error.", "var(--red)");
    }
}

async function speakTranslated() {
    if (!currentSentence.trim()) {
        showStatus("Nothing to translate.", "var(--yellow)");
        return;
    }
    const lang = document.getElementById("langSelect").value;
    const langName = document.getElementById("langSelect").options[
        document.getElementById("langSelect").selectedIndex
    ].text;
    const emoji = EMOTION_EMOJI[currentEmotion] || "😐";

    showStatus(`🌐 ${emoji} Translating to ${langName}...`, "#60a5fa");

    try {
        const res = await fetch("/api/tts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: currentSentence, lang: lang, emotion: currentEmotion })
        });
        const data = await res.json();

        if (data.audio_url) {
            addTranscriptEntry('spoken', `${currentSentence} → ${data.spoken_text}`, currentEmotion);
            await playAudio(data.audio_url);
            showStatus(`✅ ${langName} translation complete.`, "var(--green)");
        }
    } catch (err) {
        console.error(err);
        showStatus("Translation Error.", "var(--red)");
    }
}

// ── Init ──
renderPredHistory();
updateSentenceDisplay();
initCamera();
