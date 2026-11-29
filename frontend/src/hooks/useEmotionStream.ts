import { useCallback, useEffect, useRef, useState } from 'react';
import {
  EMOTION_UI,
  type AppLanguage,
  type AudioTelemetry,
  type ChatMessage,
  type EmotionLabel,
  type FusedState,
  type MoodShiftEvent,
  type TimelinePoint,
  type VideoTelemetry,
} from '../types/emotion';

const INITIAL_SCORES = {
  happy: 0.06,
  sad: 0.06,
  angry: 0.06,
  surprised: 0.06,
  fearful: 0.06,
  disgusted: 0.05,
  neutral: 0.65,
};

const INITIAL_FUSED: FusedState = {
  dominant_emotion: 'neutral',
  confidence: 0.15,
  scores: { ...INITIAL_SCORES },
  modality_weights: { video: 0, audio: 0, text: 0 },
  active_cues: [],
  modalities: {
    video: { active: false, confidence: 0, dominant: 'neutral', cues: [], scores: { ...INITIAL_SCORES } },
    audio: { active: false, confidence: 0, dominant: 'neutral', cues: [], scores: { ...INITIAL_SCORES } },
    text: { active: false, confidence: 0, dominant: 'neutral', cues: [], scores: { ...INITIAL_SCORES } },
  },
};

function resolveWsUrl(): string {
  const custom = import.meta.env.VITE_WS_URL as string | undefined;
  if (custom) return custom;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/session`;
}

function downsampleTo16k(buffer: Float32Array, inputRate: number): Int16Array {
  const targetRate = 16000;
  if (inputRate === targetRate) {
    const out = new Int16Array(buffer.length);
    for (let i = 0; i < buffer.length; i++) {
      const s = Math.max(-1, Math.min(1, buffer[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / targetRate;
  const newLength = Math.round(buffer.length / ratio);
  const out = new Int16Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < newLength) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
      accum += buffer[i];
      count++;
    }
    const sample = count > 0 ? accum / count : 0;
    const clamped = Math.max(-1, Math.min(1, sample));
    out[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return out;
}

function int16ToBase64(samples: Int16Array): string {
  const bytes = new Uint8Array(samples.buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function useEmotionStream(onAssistantReply?: (text: string) => void) {
  const [connected, setConnected] = useState(false);
  const [videoEngine, setVideoEngine] = useState<string>('initializing');
  const [llmProvider, setLlmProvider] = useState<string>('open-source:gpt-oss-20b');
  const [cameraOn, setCameraOn] = useState(false);
  const [micOn, setMicOn] = useState(false);
  const [proactiveMode, setProactiveMode] = useState(true);
  const [language, setLanguage] = useState<AppLanguage>('en');
  const languageRef = useRef<AppLanguage>('en');
  languageRef.current = language;
  const [mediaError, setMediaError] = useState<string | null>(null);
  const [needsGesture, setNeedsGesture] = useState(false);
  const [fusedState, setFusedState] = useState<FusedState>(INITIAL_FUSED);
  const [videoTelemetry, setVideoTelemetry] = useState<VideoTelemetry | null>(null);
  const [audioTelemetry, setAudioTelemetry] = useState<AudioTelemetry | null>(null);
  const [timeline, setTimeline] = useState<TimelinePoint[]>([]);
  const [moodShifts, setMoodShifts] = useState<MoodShiftEvent[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: "Hi there. Take your time — turn on your camera or mic whenever you're ready, and talk naturally. I'm here to listen.",
      emotion: 'neutral',
      confidence: 0.9,
      provider: 'system',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    },
  ]);
  const [awaitingReply, setAwaitingReply] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const frameTimerRef = useRef<number | null>(null);
  const hiddenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const calibrateNextFrameRef = useRef<boolean>(false);
  const lastHttpFrameAtRef = useRef<number>(0);
  const lastHttpAudioAtRef = useRef<number>(0);
  const latestVideoScoresRef = useRef<{ scores: Record<string, number>; confidence: number } | null>(null);
  const latestAudioScoresRef = useRef<{ scores: Record<string, number>; confidence: number } | null>(null);
  const messagesRef = useRef<ChatMessage[]>([]);
  messagesRef.current = messages;
  const onReplyRef = useRef(onAssistantReply);
  onReplyRef.current = onAssistantReply;

  const pushTimeline = useCallback((state: FusedState) => {
    setTimeline((prev) => {
      const next = [
        ...prev,
        {
          time: new Date().toLocaleTimeString([], { second: '2-digit', minute: '2-digit' }),
          emotion: state.dominant_emotion,
          confidence: state.confidence,
        },
      ];
      return next.slice(-30);
    });
    if (state.mood_shift) {
      const shiftWithTime: MoodShiftEvent = {
        ...state.mood_shift,
        time: new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        }),
      };
      setMoodShifts((prev) => [shiftWithTime, ...prev].slice(0, 8));
    }
  }, []);

  useEffect(() => {
    let active = true;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (!active) return;
      const ws = new WebSocket(resolveWsUrl());
      wsRef.current = ws;

      ws.onopen = () => {
        if (!active) return;
        setConnected(true);
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === 'session_ready') {
            setVideoEngine(msg.video_engine || 'ready');
            if (msg.llm_provider) setLlmProvider(msg.llm_provider);
            if (msg.fused_state) setFusedState(msg.fused_state);
          } else if (msg.type === 'telemetry') {
            if (msg.video) {
              setVideoTelemetry(msg.video);
              if (msg.video.engine) setVideoEngine(msg.video.engine);
            }
            if (msg.audio) setAudioTelemetry(msg.audio);
            if (msg.fused_state) {
              setFusedState(msg.fused_state);
              pushTimeline(msg.fused_state);
            }
          } else if (msg.type === 'chat_reply' || msg.type === 'proactive_reply') {
            setAwaitingReply(false);
            if (msg.provider) setLlmProvider(msg.provider);
            if (msg.fused_state) {
              setFusedState(msg.fused_state);
              pushTimeline(msg.fused_state);
            }
            const replyMsg: ChatMessage = {
              id: `ai-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              role: 'assistant',
              text: msg.reply,
              emotion: (msg.fused_state?.dominant_emotion || 'neutral') as EmotionLabel,
              confidence: Number(msg.fused_state?.confidence || 0.5),
              provider: msg.provider,
              isProactive: msg.type === 'proactive_reply',
              timestamp: new Date().toLocaleTimeString([], {
                hour: '2-digit',
                minute: '2-digit',
              }),
            };
            setMessages((prev) => [...prev, replyMsg]);
            onReplyRef.current?.(msg.reply);
          }
        } catch {
          // Ignore malformed WS frames
        }
      };

      ws.onclose = () => {
        if (!active) return;
        fetch('/api/health')
          .then((r) => (r.ok ? r.json() : null))
          .then((data) => {
            if (!active) return;
            if (data?.status === 'ok') {
              setConnected(true);
              if (data.video_engine) setVideoEngine(data.video_engine);
              if (data.llm_provider) setLlmProvider(data.llm_provider);
            } else {
              setConnected(false);
            }
          })
          .catch(() => {
            if (active) setConnected(false);
          });
        reconnectTimer = window.setTimeout(connect, 4500);
      };
    };

    // Also probe /api/health immediately so serverless HTTP environments mark Live promptly
    fetch('/api/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!active || !data) return;
        if (data.status === 'ok') {
          setConnected(true);
          if (data.video_engine) setVideoEngine(data.video_engine);
          if (data.llm_provider) setLlmProvider(data.llm_provider);
        }
      })
      .catch(() => undefined);

    connect();
    return () => {
      active = false;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, [pushTimeline]);

  const stopCamera = useCallback(() => {
    if (frameTimerRef.current) {
      window.clearInterval(frameTimerRef.current);
      frameTimerRef.current = null;
    }
    camStreamRef.current?.getTracks().forEach((t) => t.stop());
    camStreamRef.current = null;
    if (videoElRef.current) {
      videoElRef.current.srcObject = null;
    }
    setCameraOn(false);
    setVideoTelemetry(null);
  }, []);

  const startCamera = useCallback(async (): Promise<boolean> => {
    if (camStreamRef.current) return true;
    setMediaError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      camStreamRef.current = stream;
      if (videoElRef.current) {
        videoElRef.current.srcObject = stream;
        await videoElRef.current.play();
      }
      if (!hiddenCanvasRef.current) {
        hiddenCanvasRef.current = document.createElement('canvas');
        hiddenCanvasRef.current.width = 400;
        hiddenCanvasRef.current.height = 300;
      }

      frameTimerRef.current = window.setInterval(() => {
        if (document.hidden) return;
        const ws = wsRef.current;
        const vid = videoElRef.current;
        const cvs = hiddenCanvasRef.current;
        if (!vid || !cvs || vid.readyState < 2) {
          return;
        }
        const ctx = cvs.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(vid, 0, 0, cvs.width, cvs.height);
        const jpegUrl = cvs.toDataURL('image/jpeg', 0.8);
        const calibrate = calibrateNextFrameRef.current;
        calibrateNextFrameRef.current = false;

        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'video_frame', data: jpegUrl, calibrate }));
          return;
        }

        // HTTP REST fallback when WebSocket is unavailable (e.g. serverless deployment)
        const now = Date.now();
        if (now - lastHttpFrameAtRef.current < 850) return;
        lastHttpFrameAtRef.current = now;
        fetch('/api/analyze/frame', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ data: jpegUrl }),
        })
          .then((r) => (r.ok ? r.json() : null))
          .then((res) => {
            if (!res) return;
            setVideoTelemetry(res);
            if (res.face_detected && res.scores) {
              latestVideoScoresRef.current = { scores: res.scores, confidence: res.confidence };
              setFusedState((prev) => {
                const next: FusedState = {
                  ...prev,
                  dominant_emotion: res.dominant,
                  confidence: res.confidence,
                  scores: res.scores,
                  modality_weights: { video: 1, audio: 0, text: 0 },
                  active_cues: res.cue ? [res.cue] : prev.active_cues,
                  modalities: {
                    ...prev.modalities,
                    video: {
                      active: true,
                      confidence: res.confidence,
                      dominant: res.dominant,
                      cues: res.cue ? [res.cue] : [],
                      scores: res.scores,
                    },
                  },
                };
                pushTimeline(next);
                return next;
              });
            }
          })
          .catch(() => undefined);
      }, 180);

      setCameraOn(true);
      setNeedsGesture(false);
      return true;
    } catch (err) {
      setNeedsGesture(true);
      setMediaError(err instanceof Error ? err.message : 'Camera permission needed');
      stopCamera();
      return false;
    }
  }, [stopCamera]);

  const stopMic = useCallback(() => {
    micStreamRef.current?.getTracks().forEach((t) => t.stop());
    micStreamRef.current = null;
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    setMicOn(false);
    setAudioTelemetry(null);
  }, []);

  const startMic = useCallback(async (): Promise<boolean> => {
    if (micStreamRef.current) return true;
    setMediaError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
      micStreamRef.current = stream;

      const audioCtx = new AudioContext();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyserRef.current = analyser;

      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      // Zero-gain node prevents mic loopback echo in speakers while keeping processor active
      const silentSink = audioCtx.createGain();
      silentSink.gain.value = 0;

      let bufferAcc: number[] = [];
      const targetSamples = Math.round(audioCtx.sampleRate * 0.35);

      processor.onaudioprocess = (e) => {
        if (document.hidden) return;
        const input = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < input.length; i++) {
          bufferAcc.push(input[i]);
        }
        if (bufferAcc.length >= targetSamples) {
          const chunk = new Float32Array(bufferAcc.splice(0, targetSamples));
          const ws = wsRef.current;
          const pcm16 = downsampleTo16k(chunk, audioCtx.sampleRate);
          const b64 = int16ToBase64(pcm16);
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(
              JSON.stringify({
                type: 'audio_chunk',
                sample_rate: 16000,
                data: b64,
              })
            );
          } else {
            const now = Date.now();
            if (now - lastHttpAudioAtRef.current >= 1200) {
              lastHttpAudioAtRef.current = now;
              fetch('/api/analyze/audio', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ sample_rate: 16000, data: b64 }),
              })
                .then((r) => (r.ok ? r.json() : null))
                .then((res) => {
                  if (!res) return;
                  setAudioTelemetry(res);
                  if (res.speech_detected && res.scores) {
                    latestAudioScoresRef.current = { scores: res.scores, confidence: res.confidence };
                  }
                })
                .catch(() => undefined);
            }
          }
        }
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(silentSink);
      silentSink.connect(audioCtx.destination);
      setMicOn(true);
      setNeedsGesture(false);
      return true;
    } catch (err) {
      setNeedsGesture(true);
      setMediaError(err instanceof Error ? err.message : 'Microphone permission needed');
      stopMic();
      return false;
    }
  }, [stopMic]);

  const sendChatMessage = useCallback(
    (text: string) => {
      const cleaned = text.trim();
      if (!cleaned) return;
      const userMsg: ChatMessage = {
        id: `usr-${Date.now()}`,
        role: 'user',
        text: cleaned,
        emotion: fusedState.dominant_emotion,
        confidence: fusedState.confidence,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      setMessages((prev) => [...prev, userMsg]);
      setAwaitingReply(true);

      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(
          JSON.stringify({
            type: 'chat_message',
            text: cleaned,
            language: languageRef.current,
          })
        );
      } else {
        // HTTP REST fallback when WebSocket is unavailable (e.g. serverless deployment)
        const historyPayload = messagesRef.current.slice(-6).map((m) => ({
          role: m.role,
          text: m.text,
        }));
        fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: cleaned,
            history: historyPayload,
            language: languageRef.current,
            video_scores: latestVideoScoresRef.current?.scores ?? null,
            video_confidence: latestVideoScoresRef.current?.confidence ?? 0,
            audio_scores: latestAudioScoresRef.current?.scores ?? null,
            audio_confidence: latestAudioScoresRef.current?.confidence ?? 0,
          }),
        })
          .then((r) => (r.ok ? r.json() : null))
          .then((msg) => {
            setAwaitingReply(false);
            if (!msg) return;
            if (msg.provider) setLlmProvider(msg.provider);
            if (msg.fused_state) {
              setFusedState(msg.fused_state);
              pushTimeline(msg.fused_state);
            }
            const replyMsg: ChatMessage = {
              id: `ai-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              role: 'assistant',
              text: msg.reply,
              emotion: (msg.fused_state?.dominant_emotion || 'neutral') as EmotionLabel,
              confidence: Number(msg.fused_state?.confidence || 0.5),
              provider: msg.provider,
              timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
            };
            setMessages((prev) => [...prev, replyMsg]);
            onReplyRef.current?.(msg.reply);
          })
          .catch(() => {
            setAwaitingReply(false);
          });
      }
    },
    [fusedState.confidence, fusedState.dominant_emotion, pushTimeline]
  );

  const changeLanguage = useCallback((nextLang: AppLanguage) => {
    setLanguage(nextLang);
    languageRef.current = nextLang;
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'set_language', language: nextLang }));
    }
  }, []);

  const calibrateNeutral = useCallback(() => {
    calibrateNextFrameRef.current = true;
    wsRef.current?.send(JSON.stringify({ type: 'calibrate' }));
  }, []);

  const toggleProactiveMode = useCallback(() => {
    setProactiveMode((prev) => {
      const next = !prev;
      wsRef.current?.send(JSON.stringify({ type: 'set_proactive', enabled: next }));
      return next;
    });
  }, []);

  const resetSession = useCallback(() => {
    setTimeline([]);
    setMoodShifts([]);
    setFusedState(INITIAL_FUSED);
    calibrateNextFrameRef.current = true;
    wsRef.current?.send(JSON.stringify({ type: 'reset' }));
  }, []);

  // Automatically start Camera + Microphone on mount
  useEffect(() => {
    let cancelled = false;
    const autoBoot = async () => {
      if (cancelled) return;
      await Promise.all([startCamera(), startMic()]);
    };
    const timer = window.setTimeout(autoBoot, 350);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      stopCamera();
      stopMic();
    };
  }, [startCamera, startMic, stopCamera, stopMic]);

  return {
    connected,
    videoEngine,
    llmProvider,
    cameraOn,
    micOn,
    proactiveMode,
    language,
    mediaError,
    needsGesture,
    fusedState,
    videoTelemetry,
    audioTelemetry,
    timeline,
    moodShifts,
    messages,
    awaitingReply,
    videoElRef,
    analyserRef,
    startCamera,
    stopCamera,
    startMic,
    stopMic,
    sendChatMessage,
    changeLanguage,
    calibrateNeutral,
    toggleProactiveMode,
    resetSession,
  };
}
