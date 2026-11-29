import { useEffect, useRef, type RefObject } from 'react';
import { Camera, CameraOff, Crosshair, Mic, MicOff, Video } from 'lucide-react';
import { EMOTION_UI, type AudioTelemetry, type VideoTelemetry } from '../types/emotion';

interface VideoPanelProps {
  cameraOn: boolean;
  micOn: boolean;
  mediaError: string | null;
  videoElRef: RefObject<HTMLVideoElement | null>;
  analyserRef: RefObject<AnalyserNode | null>;
  videoTelemetry: VideoTelemetry | null;
  audioTelemetry: AudioTelemetry | null;
  onToggleCamera: () => void;
  onToggleMic: () => void;
  onCalibrate: () => void;
}

export function VideoPanel({
  cameraOn,
  micOn,
  mediaError,
  videoElRef,
  analyserRef,
  videoTelemetry,
  audioTelemetry,
  onToggleCamera,
  onToggleMic,
  onCalibrate,
}: VideoPanelProps) {
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!cameraOn || !videoTelemetry?.face_detected || !videoTelemetry.bbox) return;

    const { x, y, w, h } = videoTelemetry.bbox;
    const rx = (1 - x - w) * canvas.width;
    const ry = y * canvas.height;
    const rw = w * canvas.width;
    const rh = h * canvas.height;

    const ui = EMOTION_UI[videoTelemetry.dominant];
    ctx.strokeStyle = ui.color;
    ctx.lineWidth = 3;
    ctx.strokeRect(rx, ry, rw, rh);

    const badgeText = `${ui.emoji} ${ui.label} ${Math.round(videoTelemetry.confidence * 100)}%`;
    ctx.font = 'bold 13px Inter, sans-serif';
    const textW = ctx.measureText(badgeText).width + 16;
    const tagY = Math.max(4, ry - 26);
    ctx.fillStyle = ui.color;
    ctx.fillRect(rx, tagY, textW, 22);
    ctx.fillStyle = '#020617';
    ctx.fillText(badgeText, rx + 8, tagY + 15);
  }, [cameraOn, videoTelemetry]);

  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    const draw = () => {
      if (document.hidden) {
        rafId = requestAnimationFrame(draw);
        return;
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const analyser = analyserRef.current;
      if (!micOn || !analyser) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(0, canvas.height / 2);
        ctx.lineTo(canvas.width, canvas.height / 2);
        ctx.stroke();
        return;
      }

      const data = new Uint8Array(analyser.frequencyBinCount);
      analyser.getByteTimeDomainData(data);

      const activeColor = audioTelemetry?.speech_detected
        ? EMOTION_UI[audioTelemetry.dominant].color
        : '#475569';
      ctx.strokeStyle = activeColor;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      const sliceWidth = canvas.width / data.length;
      for (let i = 0; i < data.length; i++) {
        const v = data[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * sliceWidth, y);
      }
      ctx.stroke();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [micOn, analyserRef, audioTelemetry]);

  return (
    <section className="card" aria-labelledby="sensor-heading">
      <div className="card-header">
        <h2 id="sensor-heading" className="card-title">
          <Video size={18} aria-hidden="true" />
          Live Vision &amp; Audio Sensors
        </h2>
        <span className="subtle-badge">
          {videoTelemetry ? `${videoTelemetry.inference_ms} ms/frame` : 'Auto-Starting'}
        </span>
      </div>

      <div className="video-stage">
        <video ref={videoElRef} muted playsInline aria-label="Live webcam preview" />
        <canvas ref={overlayRef} width={400} height={300} aria-hidden="true" />
        {!cameraOn && (
          <div className="video-placeholder">
            <Camera size={34} aria-hidden="true" />
            <div>
              <strong>Starting Camera...</strong>
              <p style={{ margin: '4px 0 0', fontSize: '0.82rem' }}>
                Allow webcam &amp; microphone permissions or click Start Camera below.
              </p>
            </div>
          </div>
        )}
      </div>

      <div className="controls-row">
        <button
          type="button"
          className={`btn ${cameraOn ? 'btn-active' : 'btn-primary'}`}
          aria-pressed={cameraOn}
          onClick={onToggleCamera}
        >
          {cameraOn ? <CameraOff size={16} aria-hidden="true" /> : <Camera size={16} aria-hidden="true" />}
          {cameraOn ? 'Camera On' : 'Start Camera'}
        </button>

        <button
          type="button"
          className={`btn ${micOn ? 'btn-active' : 'btn-primary'}`}
          aria-pressed={micOn}
          onClick={onToggleMic}
        >
          {micOn ? <MicOff size={16} aria-hidden="true" /> : <Mic size={16} aria-hidden="true" />}
          {micOn ? 'Mic Live' : 'Start Mic'}
        </button>

        <button
          type="button"
          className="btn"
          title="Set your current relaxed face & voice as the neutral baseline"
          onClick={onCalibrate}
        >
          <Crosshair size={16} aria-hidden="true" />
          Calibrate Neutral
        </button>
      </div>

      {mediaError && (
        <p role="alert" style={{ color: '#fca5a5', fontSize: '0.82rem', marginTop: 10, marginBottom: 0 }}>
          Sensor notice: {mediaError}
        </p>
      )}

      <div className="waveform-box">
        <div className="waveform-meta">
          <span>
            Audio Prosody:{' '}
            {micOn
              ? audioTelemetry?.speech_detected
                ? `${EMOTION_UI[audioTelemetry.dominant].emoji} ${EMOTION_UI[audioTelemetry.dominant].label}`
                : 'Listening for speech...'
              : 'Mic Off'}
          </span>
          <span>
            {audioTelemetry?.speech_detected
              ? `Pitch ${audioTelemetry.pitch_hz} Hz · RMS ${audioTelemetry.rms_energy}`
              : '16 kHz Adaptive DSP'}
          </span>
        </div>
        <canvas ref={waveCanvasRef} width={360} height={50} className="waveform-canvas" />
      </div>
    </section>
  );
}
