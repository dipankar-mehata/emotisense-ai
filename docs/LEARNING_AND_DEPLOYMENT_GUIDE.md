# EmotiSense AI — Learning Guide & Free Online Deployment Tutorial

Welcome! This guide explains **how every part of your project works under the hood** (so you can learn and ace your college viva) and shows you **step-by-step how to host it online for free**.

---

## Part 1: How the Project Works (Step-by-Step Explained Simply)

### 1. Why Hybrid FastAPI + WebSockets + React is So Fast
- In a normal REST API (`POST /predict`), every single webcam frame would open a new HTTP request + headers + TLS handshake, causing massive lag.
- Instead, we open **one persistent WebSocket (`/ws/session`)** when the page loads.
- The React frontend sends small **320×240 JPEG frames** every `220 ms` (~4.5 FPS) and **400 ms chunks of 16 kHz mono PCM audio**, and pauses automatically if you switch browser tabs (`document.hidden`).
- On the backend, FastAPI runs heavy CPU inference in `asyncio.to_thread(...)` so the WebSocket event loop never blocks.

### 2. How Video Emotion Detection Works (`backend/app/video_emotion.py`)
1. **Face Detection (YuNet):** Locates your face bounding box $(x, y, w, h)$ inside the frame. YuNet is a super-fast modern neural face detector (~230 KB ONNX file).
2. **Preprocessing:** Crops the face with 8% padding, converts to grayscale, and resizes to `64×64`.
3. **Emotion Classification (FERPlus ONNX):** Runs Microsoft's `emotion-ferplus-8.onnx` Convolutional Neural Network via **ONNX Runtime** (CPUExecutionProvider). Softmax converts raw logits into probabilities for our 7 emotions in **~5–12 ms**.

### 3. How Audio Emotion Detection Works (`backend/app/audio_emotion.py`)
Instead of loading a slow 500 MB PyTorch audio model, we extract classic **acoustic prosody features** in **<2 ms** using pure NumPy + SciPy:
- **RMS Energy:** Measures loudness/intensity.
- **Voice Activity Detection (VAD):** Ignores silence (`rms < 0.012`) so background quietness doesn't pollute the fused emotion.
- **Pitch ($F_0$) via Autocorrelation:** Finds the fundamental vocal cord vibration frequency between 75 Hz and 420 Hz. Higher pitch + high variance correlates with excitement, happiness, or fear.
- **Zero-Crossing Rate (ZCR) & Spectral Centroid:** Measures vocal sharpness and brightness (angry/tense speech has high sharpness and energy; sad speech has low RMS, low pitch, and low centroid).
- **13-dim MFCCs (Mel-Frequency Cepstral Coefficients):** Captures vocal tract timbre using a 20-band Mel filterbank + Discrete Cosine Transform (`scipy.fft.dct`).

### 4. How Conversational NLP & Empathetic AI Work (`text_emotion.py` + `conversation_engine.py`)
- When you speak (via browser Web Speech API) or type in chat:
  1. `TextEmotionAnalyzer` scans tokens, checks **negation windows** (e.g., `"not happy"` flips weight toward `sad`), applies **intensifiers** (`"very"`, `"extremely"`), and inspects punctuation/casing (`!`, ALL CAPS).
  2. `MultimodalFusionEngine` fuses Video + Audio + Text using:
     $$P_{\text{raw}} = \frac{\sum w_m \cdot c_m \cdot P_m}{\sum w_m \cdot c_m}$$
     followed by **EMA temporal smoothing** ($\alpha = 0.38$) so predictions don't flicker.
  3. `EmpatheticConversationEngine` receives your message **plus the live emotion telemetry** and generates an empathetic reply (using **Gemini API** if `GEMINI_API_KEY` is set, or the built-in local empathetic engine if no key is set).

---

## Part 2: How to Run & Test Locally

1. **Run the full app in dev mode:**
   ```bash
   chmod +x start_dev.sh
   ./start_dev.sh
   ```
   Open **http://localhost:5173** in Google Chrome or Safari.

2. **Run automated backend tests:**
   ```bash
   cd backend
   ../.venv/bin/python -m pytest -v
   ```

3. **Use Free Open-Source AI Models (Ollama / Groq Llama / Hugging Face Qwen):**
   - **100% Local & Offline with Ollama (Recommended on your Mac):**
     ```bash
     ollama pull llama3.2:1b
     ollama serve
     ./start_dev.sh
     ```
     EmotiSense AI automatically detects your running Ollama model (`llama3.2`, `qwen2.5`, `mistral`, `gemma2`) with zero API keys!
   - **Or Free Cloud Open-Source Models for Online Hosting:**
     - **Groq (Free Tier, ultra-fast Llama 3.1):** `export GROQ_API_KEY="your-free-key"`
     - **Hugging Face Router (Free Tier, Qwen 2.5):** `export HF_TOKEN="your-free-token"`
     - **Zero-Key Fallback:** Even without any external model running, the built-in `local-empathetic-engine` responds immediately.

---

## Part 3: How to Deploy Online for Free (Step-by-Step)

Because we included a **production `Dockerfile`** that builds the React frontend and serves everything from a single FastAPI server on port `8000` (with HTTPS -> automatic `wss://` WebSockets!), you can deploy it **100% free** on **Render** or **Hugging Face Spaces**.

### Option A: Deploy on Render.com (Recommended — Easiest)
1. **Push your project to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial EmotiSense AI multimodal project"
   # Create a repo on github.com, then:
   git remote add origin https://github.com/<your-username>/emotisense-ai.git
   git push -u origin main
   ```
2. Go to **https://render.com** and sign in with GitHub.
3. Click **New + -> Blueprint** (or **Web Service** -> **Connect your GitHub repo**).
   - Render automatically detects `render.yaml` and `Dockerfile`!
4. Under **Environment Variables**, optionally add `GEMINI_API_KEY` (leave blank if you want local mode).
5. Click **Deploy**. In ~3–4 minutes you'll get a live HTTPS URL like `https://emotisense-ai.onrender.com` where webcam, mic, and WebSockets work from any phone or laptop!

### Option B: Deploy on Hugging Face Spaces (Docker Space — Great for AI Projects)
1. Go to **https://huggingface.co/new-space**.
2. Choose **Space SDK: Docker** (Blank template), CPU Basic (Free, 16 GB RAM!).
3. Upload your repo (or push via `git`), ensuring `Dockerfile` exposes port `7860` (on HF Spaces, set Space variable `PORT=7860` in Settings -> Variables, or change `ENV PORT=7860` in `Dockerfile`).
4. HF Spaces builds your container and hosts it permanently at `https://huggingface.co/spaces/<username>/emotisense-ai`!

> **Important Browser Note:** Browsers only allow `getUserMedia` (Webcam & Microphone) on `localhost` or **HTTPS** URLs. Both Render and Hugging Face Spaces automatically give you HTTPS!
