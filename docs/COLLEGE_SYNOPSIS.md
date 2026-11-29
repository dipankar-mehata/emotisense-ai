# PROJECT SYNOPSIS

## 1. Title of the Project
**EmotiSense AI: Real-Time Multimodal Human Emotion Detection and Empathetic Conversational Companion Using Video, Audio, and Natural Language Processing**

---

## 2. Student & Academic Details *(Fill Before Submission)*
- **Student Name(s):** [Your Name / Team Members]
- **Roll Number / Registration No.:** [Your Roll Number]
- **Course & Branch:** [B.Tech / B.E. / BCA / MCA — Computer Science & Engineering / AI & ML]
- **Semester / Academic Year:** [Semester / 2026–2027]
- **Project Guide:** [Guide Name & Designation]
- **Department & Institution:** [Department Name, College/University Name]

---

## 3. Abstract
Human communication is inherently multimodal: people express emotions simultaneously through facial expressions, vocal tone (prosody), and spoken words. Traditional emotion recognition systems rely on a single modality (such as static facial images or text sentiment alone), which reduces accuracy when lighting is poor, the user is silent, or sarcasm and mixed emotions occur.

This project presents **EmotiSense AI**, a real-time, low-latency multimodal human emotion detection and empathetic conversational AI system. The system captures live webcam video and microphone audio in a modern React web interface and streams lightweight compressed data over a bidirectional **WebSocket** to a **FastAPI** Python backend. The backend processes three parallel modalities:
1. **Visual Modality:** Neural face detection (**YuNet** with 5-point eye/mouth landmark alignment and CLAHE lighting normalization) combined with a prior-debiased, baseline-calibrated **FERPlus ONNX** Convolutional Neural Network to classify facial expressions across 7 canonical emotion classes (*Happy, Sad, Angry, Surprised, Fearful, Disgusted, Neutral*) in ~5–12 ms per frame on CPU.
2. **Acoustic Modality:** Speaker-adaptive pure **NumPy/SciPy** signal processing to extract fundamental pitch ($F_0$), Root Mean Square (RMS) energy ratios, Zero-Crossing Rate (ZCR), Spectral Centroid, Spectral Flux, and 13 Mel-Frequency Cepstral Coefficients (MFCCs) in under 2 ms.
3. **Conversational Text & Voice Modality:** Auto-started hands-free **real-time voice conversation** (Web Speech API + Text-to-Speech) analyzed using negation-aware affective Natural Language Processing (NLP).

A **Confidence-Weighted Late Fusion Engine** with **Adaptive Exponential Moving Average (EMA)** temporal smoothing and **Mood-Shift Event Detection** combines active modalities dynamically, preventing frame-to-frame jitter and noticing sudden emotional transitions. Finally, the fused emotional state conditions an **Empathetic Conversational AI Engine** powered by **free open-source AI models** (local **Ollama**, **Hugging Face Qwen/Llama**, **Pollinations `gpt-oss-20b`**, and an offline local empathetic fallback) to generate context-aware, spoken replies in real time.

---

## 4. Introduction
Affective computing bridges human emotional intelligence and artificial intelligence. With the rapid growth of online education, telehealth, customer support, and mental wellness companions, software systems must understand *how* a user feels—not merely *what* they type.

Single-modality systems suffer from practical failure modes:
- **Video-only systems** fail when a user looks away, covers their face, or is in dim lighting.
- **Audio-only systems** cannot classify emotion during silence or background noise.
- **Text-only systems** miss vocal stress, hesitation, or facial micro-expressions.

**EmotiSense AI** solves these limitations by uniting live computer vision, speech signal processing, and conversational AI in an interactive web application that runs efficiently on standard CPUs and deploys easily to the cloud.

---

## 5. Problem Statement
Existing academic and commercial emotion recognition prototypes often exhibit three major drawbacks:
1. **Unimodal Blindness:** Most student and open-source projects classify only facial images or only text, ignoring vocal tone and conversational context.
2. **High Latency & Heavy Resource Footprint:** Using unoptimized deep-learning frameworks (e.g., full TensorFlow/PyTorch pipelines on every frame) causes lag, high memory usage, and difficult cloud deployment.
3. **Passive Output Without Interaction:** Many systems merely print an emotion label instead of engaging the user in a meaningful, adaptive conversation.

**Objective:** Design and implement an efficient, real-time, cloud-deployable multimodal emotion detection AI that fuses video, audio, and conversation signals dynamically and interacts empathetically with the user.

---

## 6. Objectives of the Project
1. To capture and stream live webcam video and microphone audio efficiently from a browser without heavy client-side plugins.
2. To implement fast CPU facial expression recognition using **YuNet** face detection and **FERPlus ONNX Runtime**.
3. To implement low-latency vocal prosody and spectral feature extraction (**Pitch $F_0$, RMS Energy, ZCR, Spectral Centroid, MFCCs**) using **NumPy** and **SciPy**.
4. To analyze conversational text/transcripts with negation-aware affective NLP scoring.
5. To design a **Confidence-Weighted Late Fusion** and **EMA Smoothing** algorithm that unifies all three modalities into a stable 7-class emotion probability vector.
6. To build an interactive **Empathetic AI Companion** (with optional Text-to-Speech and Speech-to-Text) and deploy the full-stack application online.

---

## 7. Literature Survey / Existing vs. Proposed System

| Parameter | Existing Systems | Proposed System (EmotiSense AI) |
| :--- | :--- | :--- |
| **Modalities Used** | Usually single modality (Face *or* Text *or* Audio) | **Tri-modal fusion** (Video + Audio + Conversation Text) |
| **Inference Engine** | Heavy PyTorch/Keras models requiring GPU | **ONNX Runtime + NumPy/SciPy** (<15 ms total latency on CPU) |
| **Communication** | Slow HTTP polling per frame | **Full-duplex WebSockets** (`/ws/session`) |
| **Temporal Stability** | Frame-by-frame flickering predictions | **EMA Temporal Smoothing** ($\alpha = 0.38$) |
| **User Interaction** | Static label display | **Empathetic Conversational AI** with voice & text support |
| **Cloud Deployment** | Difficult due to >2 GB dependencies | **Lightweight Docker + Render/Cloud-ready** |

### Key References Studied
1. Barsoum, E., Zhang, C., Ferrer, C. C., & Zhang, Z. (2016). *Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution (FERPlus)*. ACM ICMI.
2. Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. PLOS ONE.
3. Poria, S., Cambria, E., Bajpai, R., & Hussain, A. (2017). *A review of affective computing: From unimodal analysis to multimodal fusion*. Information Fusion, Elsevier.
4. Busso, C., et al. (2008). *IEMOCAP: Interactive emotional dyadic motion capture database*. Language Resources and Evaluation.

---

## 8. Proposed Methodology & System Architecture

### 8.1 High-Level Architecture
```
+-----------------------------------------------------------------------+
|                     REACT + TYPESCRIPT FRONTEND                       |
|  [Webcam 320x240 @ 4.5 FPS]  [Mic 16kHz PCM]  [Speech/Text Chat UI]   |
+------------------------------+----------------------------------------+
                               |  Full-Duplex WebSocket (/ws/session)
                               v
+-----------------------------------------------------------------------+
|                        FASTAPI PYTHON BACKEND                         |
|                                                                       |
|  +------------------+   +-------------------+   +------------------+  |
|  | Video Pipeline   |   | Audio Pipeline    |   | Text Pipeline    |  |
|  | YuNet + FERPlus  |   | RMS, Pitch F0,    |   | Negation-Aware   |  |
|  | ONNX Runtime     |   | ZCR, Centroid,    |   | Lexical & Cue    |  |
|  | (~5-12 ms)       |   | 13 MFCCs (<2 ms)  |   | Scorer (<1 ms)   |  |
|  +--------+---------+   +---------+---------+   +--------+---------+  |
|           |                       |                      |            |
|           +-----------------------+----------------------+            |
|                                   v                                   |
|           +-----------------------------------------------+           |
|           |  Confidence-Weighted Late Fusion + EMA Filter |           |
|           |  Base Weights: Video=0.45, Audio=0.30, Text=0.25          |
|           +-----------------------+-----------------------+           |
|                                   v                                   |
|           +-----------------------------------------------+           |
|           |     Empathetic Conversational AI Engine       |           |
|           |  (Gemini API / OpenAI-compat / Local Fallback)|           |
|           +-----------------------------------------------+           |
+-----------------------------------------------------------------------+
```

### 8.2 Mathematical Formulation of Multimodal Fusion
Let the canonical emotion vector space be $E = \{\text{happy}, \text{sad}, \text{angry}, \text{surprised}, \text{fearful}, \text{disgusted}, \text{neutral}\}$.
For each modality $m \in \{\text{video}, \text{audio}, \text{text}\}$, the system computes a normalized probability distribution $\mathbf{P}_m \in [0, 1]^7$ and a modality confidence score $c_m \in [0, 1]$.

1. **Dynamic Effective Weight:**
   $$w_m^{\text{eff}} = \begin{cases} w_m^{\text{base}} \cdot c_m, & \text{if modality } m \text{ is active and within TTL} \\ 0, & \text{otherwise} \end{cases}$$
   with $w_{\text{video}}^{\text{base}} = 0.45$, $w_{\text{audio}}^{\text{base}} = 0.30$, $w_{\text{text}}^{\text{base}} = 0.25$.

2. **Confidence-Weighted Late Fusion:**
   $$\mathbf{P}_{\text{raw}}(t) = \frac{\sum_{m} w_m^{\text{eff}} \cdot \mathbf{P}_m(t)}{\sum_{m} w_m^{\text{eff}}}$$

3. **Temporal Exponential Moving Average (EMA) Smoothing:**
   $$\mathbf{P}_{\text{fused}}(t) = \alpha \mathbf{P}_{\text{raw}}(t) + (1 - \alpha)\mathbf{P}_{\text{fused}}(t - 1), \quad \alpha = 0.38$$

This formulation automatically adapts when one or more sensors are muted/inactive and prevents sudden classification flicker.

---

## 9. Module Description
1. **Frontend Capture & Visualization Module (`frontend/`):**
   - Captures webcam frames via `navigator.mediaDevices.getUserMedia` and draws a mirrored bounding box and live confidence badge on `<canvas>`.
   - Downsamples microphone input via Web Audio API to 16 kHz Int16 PCM chunks and renders a real-time time-domain waveform.
   - Integrates Web Speech API (`SpeechRecognition`) for hands-free voice conversation and `speechSynthesis` for spoken AI replies.
2. **Facial Emotion Recognition Module (`video_emotion.py`):**
   - Detects faces using **YuNet** (with OpenCV Haar Cascade fallback) and classifies 64×64 grayscale face crops using Microsoft **FERPlus ONNX**.
3. **Speech Acoustic Prosody Module (`audio_emotion.py`):**
   - Performs Voice Activity Detection (VAD) via RMS energy, estimates pitch $F_0$ via normalized autocorrelation (75–420 Hz), and computes ZCR, Spectral Centroid, Spectral Flux, and 13 MFCCs.
4. **Conversational NLP Module (`text_emotion.py`):**
   - Evaluates emotion cues, negation scopes (e.g., *"not happy"*), intensifiers (*"very"*, *"extremely"*), and punctuation/casing emphasis.
5. **Multimodal Fusion & Dialogue Module (`fusion_engine.py`, `conversation_engine.py`):**
   - Combines modality probabilities and injects real-time emotion telemetry into the empathetic AI prompt.

---

## 10. Technology Stack & Requirements

### 10.1 Software Requirements
- **Frontend:** React 19, TypeScript, Vite, Lucide Icons, WebRTC (`getUserMedia`), Web Audio API, Web Speech API
- **Backend:** Python 3.12+, FastAPI, Uvicorn, WebSockets, Pydantic, HTTPX
- **AI / Signal Processing:** ONNX Runtime, OpenCV (`opencv-python-headless`), NumPy, SciPy, Scikit-learn
- **Pretrained Models:** `emotion-ferplus-8.onnx` (FERPlus CNN), `face_detection_yunet_2023mar.onnx` (YuNet)
- **Deployment & DevOps:** Docker (multi-stage build), Render / Hugging Face Spaces / Railway, Pytest

### 10.2 Hardware Requirements
- **Development / Client:** Any laptop/PC with 4 GB+ RAM, Dual-core CPU, standard Webcam & Microphone, modern browser (Chrome / Edge / Safari).
- **Cloud Server:** 512 MB – 1 GB RAM CPU instance (no dedicated GPU required due to ONNX CPU optimization).

---

## 11. Expected Outcomes & Applications
1. **Real-Time Accuracy & Speed:** Responsive multimodal emotion tracking (<20 ms backend inference per update) with live modality breakdown and timeline visualization.
2. **Practical Applications:**
   - **Mental Health & Wellness Companions:** Detecting stress, anxiety, or sadness during daily check-ins.
   - **EdTech & Smart Tutoring:** Sensing student confusion, frustration, or engagement during online classes.
   - **Customer Experience & HR Interviews:** Analyzing affective feedback during remote conversations.

---

## 12. Proposed Project Timeline (12 Weeks)
- **Weeks 1–2:** Literature review, dataset/model selection (FERPlus, YuNet, acoustic prosody), architecture design.
- **Weeks 3–5:** Backend development (Video ONNX pipeline, Audio NumPy/SciPy DSP pipeline, Text NLP scorer).
- **Weeks 6–7:** Multimodal confidence-weighted fusion engine & WebSocket streaming API.
- **Weeks 8–9:** React + TypeScript live dashboard, canvas HUD overlay, audio waveform, and empathetic chat UI.
- **Weeks 10–11:** Unit/integration testing (`pytest`), latency profiling, and cloud deployment via Docker.
- **Week 12:** Final documentation, project report, and live college demonstration.

---

## 13. Conclusion & Future Scope
**EmotiSense AI** demonstrates that accurate, real-time multimodal emotion detection does not require expensive GPU servers. By combining lightweight ONNX vision models, mathematical audio DSP, affective NLP, and confidence-weighted fusion over WebSockets, the system delivers responsive and empathetic human-AI interaction.

**Future Scope:**
- Fine-tuning custom multimodal transformer models (e.g., HuBERT + ViT) on RAVDESS and IEMOCAP datasets.
- Adding multi-person face tracking and speaker diarization for group video calls.
- Supporting multilingual speech recognition and emotion lexicons (Hindi, Spanish, etc.).
