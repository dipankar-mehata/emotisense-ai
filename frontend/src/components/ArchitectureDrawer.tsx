import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';

interface ArchitectureDrawerProps {
  open: boolean;
  videoEngine: string;
  onClose: () => void;
}

export function ArchitectureDrawer({ open, videoEngine, onClose }: ArchitectureDrawerProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    closeBtnRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="dialog-backdrop" role="presentation" onClick={onClose}>
      <div
        className="dialog-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="arch-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="card-header">
          <h2 id="arch-title" style={{ margin: 0, fontSize: '1.15rem' }}>
            How EmotiSense AI Works (Viva &amp; Architecture Guide)
          </h2>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn"
            aria-label="Close architecture guide"
            onClick={onClose}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          EmotiSense AI performs <strong>confidence-weighted late multimodal fusion</strong> across
          three real-time human communication channels over a single low-latency WebSocket:
        </p>

        <div className="arch-grid">
          <div className="arch-step">
            <strong>1. Video Modality (Eye-Aligned Vision)</strong>
            <p style={{ margin: '6px 0 0', color: 'var(--text-muted)' }}>
              Webcam auto-starts and sends 400&times;300 frames. Backend runs <strong>YuNet</strong>{' '}
              5-landmark eye alignment + CLAHE contrast + <strong>{videoEngine}</strong> with
              prior-bias &amp; neutral baseline calibration.
            </p>
          </div>

          <div className="arch-step">
            <strong>2. Audio Modality (Speaker-Adaptive DSP)</strong>
            <p style={{ margin: '6px 0 0', color: 'var(--text-muted)' }}>
              Web Audio streams 16 kHz PCM. Pure NumPy/SciPy adapts to your noise floor &amp; vocal
              baseline (Pitch F0, RMS ratio, ZCR, Centroid, 13 MFCCs) to catch tone shifts fast.
            </p>
          </div>

          <div className="arch-step">
            <strong>3. Real-Time Open-Source Voice AI</strong>
            <p style={{ margin: '6px 0 0', color: 'var(--text-muted)' }}>
              Continuous hands-free speech recognition + TTS voice loop powered by free open-source
              LLMs (<strong>Ollama / Qwen / gpt-oss-20b</strong>) with live mood-shift check-ins.
            </p>
          </div>
        </div>

        <div
          style={{
            marginTop: 14,
            padding: 12,
            borderRadius: 12,
            background: 'var(--surface-subtle)',
            border: '1px solid var(--border)',
            fontSize: '0.84rem',
          }}
        >
          <strong>Fusion Formula:</strong>{' '}
          <code>P_raw = Sum(w_m * c_m * P_m) / Sum(w_m * c_m)</code> with base weights{' '}
          <code>Video=0.45, Audio=0.30, Text=0.25</code>, followed by Exponential Moving Average
          (<code>alpha=0.38</code>) so detected emotions stay smooth and stable.
        </div>
      </div>
    </div>
  );
}
