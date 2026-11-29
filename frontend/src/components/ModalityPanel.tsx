import { Activity, Sparkles } from 'lucide-react';
import {
  EMOTION_UI,
  type EmotionLabel,
  type FusedState,
  type MoodShiftEvent,
  type TimelinePoint,
} from '../types/emotion';

interface ModalityPanelProps {
  fusedState: FusedState;
  timeline: TimelinePoint[];
  moodShifts: MoodShiftEvent[];
}

const ORDERED_EMOTIONS: EmotionLabel[] = [
  'happy',
  'neutral',
  'sad',
  'angry',
  'surprised',
  'fearful',
  'disgusted',
];

export function ModalityPanel({ fusedState, timeline, moodShifts }: ModalityPanelProps) {
  const dom = fusedState.dominant_emotion;
  const ui = EMOTION_UI[dom];
  const activeCues = fusedState.active_cues || [];

  return (
    <section className="card" aria-labelledby="fusion-heading" aria-live="polite">
      <div className="card-header">
        <h2 id="fusion-heading" className="card-title">
          <Activity size={18} aria-hidden="true" />
          Real-Time Mood &amp; Fusion
        </h2>
        <span className="subtle-badge">Adaptive EMA</span>
      </div>

      <div
        className="fused-hero"
        style={{ background: ui.bg, borderColor: `${ui.color}66` }}
      >
        <div>
          <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Fused Emotion State
          </div>
          <div className="fused-emotion-name" style={{ color: ui.color }}>
            <span aria-hidden="true">{ui.emoji}</span>
            <span>{ui.label}</span>
          </div>
          {activeCues.length > 0 && (
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 2 }}>
              Cues: {activeCues.join(' · ')}
            </div>
          )}
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontSize: '1.5rem', fontWeight: 800 }}>
            {Math.round(fusedState.confidence * 100)}%
          </div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Confidence</div>
        </div>
      </div>

      <div className="prob-list">
        {ORDERED_EMOTIONS.map((emotion) => {
          const pct = Math.round((fusedState.scores[emotion] || 0) * 100);
          const meta = EMOTION_UI[emotion];
          return (
            <div key={emotion} className="prob-row">
              <span>
                {meta.emoji} {meta.label}
              </span>
              <div
                className="prob-track"
                role="progressbar"
                aria-valuenow={pct}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label={`${meta.label} probability`}
              >
                <div
                  className="prob-fill"
                  style={{ width: `${pct}%`, background: meta.color }}
                />
              </div>
              <span style={{ textAlign: 'right', color: 'var(--text-muted)' }}>{pct}%</span>
            </div>
          );
        })}
      </div>

      <div className="modality-cards">
        {(['video', 'audio', 'text'] as const).map((mod) => {
          const detail = fusedState.modalities[mod];
          const weight = Math.round((fusedState.modality_weights[mod] || 0) * 100);
          const modUi = EMOTION_UI[detail.dominant];
          const label = mod === 'video' ? 'Video' : mod === 'audio' ? 'Audio' : 'Voice Words';
          return (
            <div key={mod} className="modality-mini">
              <div style={{ color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between' }}>
                <span>{label}</span>
                <span>{weight}% wt</span>
              </div>
              <strong style={{ color: detail.active ? modUi.color : 'var(--text-muted)' }}>
                {detail.active ? `${modUi.emoji} ${modUi.label}` : 'Inactive'}
              </strong>
              <span style={{ color: 'var(--text-muted)' }}>
                {detail.active ? `${Math.round(detail.confidence * 100)}% conf` : 'Waiting signal'}
              </span>
            </div>
          );
        })}
      </div>

      <div style={{ marginTop: 12 }}>
        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: 4 }}>
          Mood Timeline ({timeline.length} samples)
        </div>
        <div className="timeline-strip" aria-label="Recent emotion timeline">
          {timeline.length === 0 ? (
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', margin: 'auto' }}>
              Timeline updates automatically as you look &amp; speak
            </span>
          ) : (
            timeline.map((pt, i) => (
              <div
                key={`${pt.time}-${i}`}
                className="timeline-bar"
                title={`${pt.time}: ${EMOTION_UI[pt.emotion].label} (${Math.round(pt.confidence * 100)}%)`}
                style={{
                  height: `${Math.max(22, Math.round(pt.confidence * 100))}%`,
                  background: EMOTION_UI[pt.emotion].color,
                }}
              />
            ))
          )}
        </div>
      </div>

      <div className="shifts-box">
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: 6 }}>
          <Sparkles size={13} aria-hidden="true" />
          <span>Detected Mood &amp; Signal Shifts</span>
        </div>
        {moodShifts.length === 0 ? (
          <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
            Smile, frown, raise your pitch, or speak excitedly to see live mood transitions.
          </div>
        ) : (
          <div className="shift-list">
            {moodShifts.slice(0, 4).map((s, idx) => (
              <div key={`${s.time}-${idx}`} className="shift-item">
                <span>
                  {EMOTION_UI[s.from_emotion].emoji} {EMOTION_UI[s.from_emotion].label} &rarr;{' '}
                  <strong style={{ color: EMOTION_UI[s.to_emotion].color }}>
                    {EMOTION_UI[s.to_emotion].emoji} {EMOTION_UI[s.to_emotion].label}
                  </strong>{' '}
                  <span style={{ color: 'var(--text-muted)' }}>({s.source})</span>
                </span>
                <span style={{ color: 'var(--text-muted)' }}>{s.time}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
