import { useState } from 'react';
import { Activity, ChevronDown, ChevronUp, Sparkles } from 'lucide-react';
import {
  EMOTION_UI,
  type AppLanguage,
  type EmotionLabel,
  type FusedState,
  type MoodShiftEvent,
  type TimelinePoint,
} from '../types/emotion';

interface ModalityPanelProps {
  fusedState: FusedState;
  timeline: TimelinePoint[];
  moodShifts: MoodShiftEvent[];
  language: AppLanguage;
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

export function ModalityPanel({ fusedState, timeline, moodShifts, language }: ModalityPanelProps) {
  const [showDetails, setShowDetails] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);

  const dom = fusedState.dominant_emotion;
  const ui = EMOTION_UI[dom];
  const emoLabel = (e: EmotionLabel) =>
    language === 'hi' ? EMOTION_UI[e].labelHi : EMOTION_UI[e].label;

  const inspectedPoint =
    selectedIdx !== null && timeline[selectedIdx] ? timeline[selectedIdx] : null;

  return (
    <section className="card" aria-labelledby="fusion-heading" aria-live="polite">
      <div className="card-header">
        <h2 id="fusion-heading" className="card-title">
          <Activity size={17} aria-hidden="true" />
          {language === 'hi' ? 'आपका वर्तमान मूड' : 'Mood Reflection'}
        </h2>
        <span className="subtle-badge">
          {language === 'hi' ? 'लाइव विश्लेषण' : 'Live'}
        </span>
      </div>

      <div className="fused-hero">
        <div>
          <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)', fontWeight: 500 }}>
            {language === 'hi' ? 'अभी आपका भाव' : 'How you seem right now'}
          </div>
          <div className="fused-emotion-name">
            <span aria-hidden="true">{ui.emoji}</span>
            <span>{language === 'hi' ? `${ui.labelHi} (${ui.label})` : ui.label}</span>
          </div>
          <div className="fused-note">
            {language === 'hi' ? ui.noteHi : ui.note}
          </div>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div className="confidence-figure">
            {Math.round(fusedState.confidence * 100)}%
          </div>
          <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
            {language === 'hi' ? 'विश्वास' : 'Certainty'}
          </div>
        </div>
      </div>

      <div className="prob-list">
        {ORDERED_EMOTIONS.map((emotion) => {
          const pct = Math.round((fusedState.scores[emotion] || 0) * 100);
          const meta = EMOTION_UI[emotion];
          const isDom = emotion === dom;
          return (
            <div key={emotion} className="prob-row">
              <span style={{ fontWeight: isDom ? 600 : 400, color: isDom ? 'var(--text)' : 'var(--text-muted)' }}>
                {meta.emoji} {emoLabel(emotion)}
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
                  style={{
                    width: `${pct}%`,
                    background: isDom ? 'var(--accent)' : '#B8BCB5',
                  }}
                />
              </div>
              <span style={{ textAlign: 'right', color: 'var(--text-muted)', fontVariantNumeric: 'tabular-nums' }}>
                {pct}%
              </span>
            </div>
          );
        })}
      </div>

      <div style={{ marginTop: 14 }}>
        <div className="timeline-header">
          <span>
            {language === 'hi' ? 'मूड टाइमलाइन' : 'Recent Mood Flow'} ({timeline.length})
          </span>
          <span>
            {inspectedPoint
              ? `${inspectedPoint.time} · ${EMOTION_UI[inspectedPoint.emotion].emoji} ${emoLabel(inspectedPoint.emotion)} (${Math.round(inspectedPoint.confidence * 100)}%)`
              : timeline.length > 0
                ? 'Tap a bar to inspect'
                : ''}
          </span>
        </div>
        <div className="timeline-strip" aria-label="Recent emotion timeline">
          {timeline.length === 0 ? (
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', margin: 'auto' }}>
              Updates gently as you look &amp; speak
            </span>
          ) : (
            timeline.map((pt, i) => {
              const isSelected = selectedIdx === i;
              return (
                <button
                  key={`${pt.time}-${i}`}
                  type="button"
                  className={`timeline-bar ${isSelected ? 'selected' : ''}`}
                  aria-label={`${pt.time}: ${EMOTION_UI[pt.emotion].label} ${Math.round(pt.confidence * 100)}%`}
                  title={`${pt.time}: ${EMOTION_UI[pt.emotion].label} (${Math.round(pt.confidence * 100)}%)`}
                  onClick={() => setSelectedIdx(isSelected ? null : i)}
                  onMouseEnter={() => setSelectedIdx(i)}
                  onMouseLeave={() => setSelectedIdx(null)}
                  style={{
                    height: `${Math.max(22, Math.round(pt.confidence * 100))}%`,
                    background: pt.emotion === dom ? 'var(--accent)' : '#949992',
                  }}
                />
              );
            })
          )}
        </div>
      </div>

      <button
        type="button"
        className="btn details-toggle"
        aria-expanded={showDetails}
        onClick={() => setShowDetails((prev) => !prev)}
      >
        <span>
          {language === 'hi'
            ? showDetails
              ? 'सिग्नल विवरण छिपाएं'
              : 'सिग्नल विवरण देखें'
            : showDetails
              ? 'Hide Signal Details'
              : 'Show Signal Details'}
        </span>
        {showDetails ? <ChevronUp size={15} aria-hidden="true" /> : <ChevronDown size={15} aria-hidden="true" />}
      </button>

      {showDetails && (
        <div>
          <div className="modality-cards">
            {(['video', 'audio', 'text'] as const).map((mod) => {
              const detail = fusedState.modalities[mod];
              const weight = Math.round((fusedState.modality_weights[mod] || 0) * 100);
              const modUi = EMOTION_UI[detail.dominant];
              const label = mod === 'video' ? 'Face' : mod === 'audio' ? 'Voice' : 'Words';
              return (
                <div key={mod} className="modality-mini">
                  <div style={{ color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between' }}>
                    <span>{label}</span>
                    <span>{weight}%</span>
                  </div>
                  <strong style={{ color: detail.active ? 'var(--text)' : 'var(--text-muted)' }}>
                    {detail.active ? `${modUi.emoji} ${emoLabel(detail.dominant)}` : 'Waiting'}
                  </strong>
                  <span style={{ color: 'var(--text-muted)' }}>
                    {detail.active ? `${Math.round(detail.confidence * 100)}% conf` : 'No signal'}
                  </span>
                </div>
              );
            })}
          </div>

          <div className="shifts-box">
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: 6 }}>
              <Sparkles size={13} aria-hidden="true" />
              <span>Recent Mood Shifts</span>
            </div>
            {moodShifts.length === 0 ? (
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                Natural shifts in expression or tone will appear here.
              </div>
            ) : (
              <div className="shift-list">
                {moodShifts.slice(0, 4).map((s, idx) => (
                  <div key={`${s.time}-${idx}`} className="shift-item">
                    <span>
                      {EMOTION_UI[s.from_emotion].emoji} {emoLabel(s.from_emotion)} &rarr;{' '}
                      <strong>
                        {EMOTION_UI[s.to_emotion].emoji} {emoLabel(s.to_emotion)}
                      </strong>{' '}
                      <span style={{ color: 'var(--text-muted)' }}>({s.source})</span>
                    </span>
                    <span style={{ color: 'var(--text-muted)' }}>{s.time}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
