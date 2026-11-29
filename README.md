# EmotiSense AI — Multimodal Human Emotion Detection & Conversational Companion

**EmotiSense AI** is a real-time multimodal emotion recognition and empathetic conversational AI system. It fuses **facial expressions (Video)**, **vocal acoustic prosody (Audio)**, and **spoken/typed language (Conversation)** over a low-latency WebSocket pipeline.

## Architecture Highlights

- **Video Pipeline (`backend/app/video_emotion.py`)**: YuNet neural face detection + Microsoft **FERPlus ONNX** CNN (`emotion-ferplus-8.onnx`), ~5–12 ms/frame on CPU.
- **Audio Pipeline (`backend/app/audio_emotion.py`)**: Pure NumPy/SciPy real-time acoustic prosody extractor (RMS energy, Pitch $F_0$ via autocorrelation, Zero-Crossing Rate, Spectral Centroid, Spectral Flux, and 13-dim MFCCs) in <2 ms.
- **Conversation Pipeline (`backend/app/text_emotion.py` + `conversation_engine.py`)**: Negation-aware affective NLP scorer + empathetic dialogue generator (supports Gemini API, OpenAI-compatible APIs, or zero-key built-in local engine).
- **Multimodal Fusion (`backend/app/fusion_engine.py`)**: Confidence-weighted late fusion with temporal Exponential Moving Average (EMA) smoothing across 7 emotions (`happy`, `sad`, `angry`, `surprised`, `fearful`, `disgusted`, `neutral`).
- **Live Streaming UI (`frontend/`)**: React + TypeScript + Vite dashboard with live webcam HUD bounding box, Web Audio waveform visualizer, Web Speech API voice input, optional TTS voice output, and an interactive *How It Works* modal.

## Quick Start (Local)

### 1. Run Backend & Frontend Together
```bash
chmod +x start_dev.sh
./start_dev.sh
```
Open **http://localhost:5173** in Chrome/Edge/Safari.

### 2. Run Automated Tests
```bash
cd backend && ../.venv/bin/python -m pytest -v
```

### 3. Production Build (Single Server)
```bash
cd frontend && npm run build
cd ../backend && ../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000**.

## Documentation for College & Learning
- **College Synopsis**: [`docs/COLLEGE_SYNOPSIS.md`](docs/COLLEGE_SYNOPSIS.md)
- **Learning & Free Online Deployment Guide**: [`docs/LEARNING_AND_DEPLOYMENT_GUIDE.md`](docs/LEARNING_AND_DEPLOYMENT_GUIDE.md)
