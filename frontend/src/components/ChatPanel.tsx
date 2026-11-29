import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  AudioLines,
  MessageSquareHeart,
  Mic,
  MicOff,
  Send,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { EMOTION_UI, type ChatMessage, type EmotionLabel } from '../types/emotion';

interface ChatPanelProps {
  messages: ChatMessage[];
  awaitingReply: boolean;
  currentEmotion: EmotionLabel;
  llmProvider: string;
  ttsEnabled: boolean;
  proactiveMode: boolean;
  speechSupported: boolean;
  voiceActive: boolean;
  listening: boolean;
  aiSpeaking: boolean;
  interimText: string;
  onToggleTts: () => void;
  onToggleProactive: () => void;
  onToggleVoiceLoop: () => void;
  onInterruptSpeech: () => void;
  onSendMessage: (text: string) => void;
}

export function ChatPanel({
  messages,
  awaitingReply,
  currentEmotion,
  llmProvider,
  ttsEnabled,
  proactiveMode,
  speechSupported,
  voiceActive,
  listening,
  aiSpeaking,
  interimText,
  onToggleTts,
  onToggleProactive,
  onToggleVoiceLoop,
  onInterruptSpeech,
  onSendMessage,
}: ChatPanelProps) {
  const [draft, setDraft] = useState('');
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, awaitingReply]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!draft.trim()) return;
    onSendMessage(draft);
    setDraft('');
  };

  const ui = EMOTION_UI[currentEmotion];
  const orbState = aiSpeaking
    ? 'Speaking...'
    : awaitingReply
      ? 'Thinking...'
      : listening
        ? 'Listening (Live Voice)...'
        : voiceActive
          ? 'Voice Ready'
          : 'Voice Paused';

  return (
    <section className="card chat-card chat-column" aria-labelledby="chat-heading">
      <div className="card-header">
        <h2 id="chat-heading" className="card-title">
          <MessageSquareHeart size={18} aria-hidden="true" />
          Real-Time Voice AI Companion
        </h2>
        <span className="subtle-badge" title="Active Open-Source AI Model">
          {llmProvider}
        </span>
      </div>

      {/* Interactive Animated Voice Companion Orb */}
      <div
        className="voice-orb-bar"
        style={{ borderColor: `${ui.color}55`, background: ui.bg }}
      >
        <button
          type="button"
          className={`voice-orb ${listening || aiSpeaking ? 'pulsing' : ''}`}
          style={{
            background: `radial-gradient(circle at 30% 30%, ${ui.color}, #1e293b)`,
            boxShadow: `0 0 24px ${ui.color}66`,
          }}
          aria-label={
            aiSpeaking
              ? 'Interrupt AI voice'
              : voiceActive
                ? 'Pause real-time voice conversation'
                : 'Resume real-time voice conversation'
          }
          onClick={aiSpeaking ? onInterruptSpeech : onToggleVoiceLoop}
        >
          {aiSpeaking ? (
            <Square size={18} aria-hidden="true" />
          ) : (
            <AudioLines size={22} aria-hidden="true" />
          )}
        </button>

        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontWeight: 700, fontSize: '0.9rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <span>{orbState}</span>
            <span style={{ color: ui.color, fontSize: '0.82rem' }}>
              {ui.emoji} {ui.label}
            </span>
          </div>
          <div style={{ fontSize: '0.77rem', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
            {interimText
              ? `Hearing: "${interimText}"`
              : speechSupported
                ? 'Speak freely—AI replies automatically when you pause.'
                : 'Browser speech dictation unavailable; type below to converse.'}
          </div>
        </div>

        <div style={{ display: 'flex', gap: 6 }}>
          <button
            type="button"
            className={`btn ${proactiveMode ? 'btn-active' : ''}`}
            aria-pressed={proactiveMode}
            title="AI proactively checks in when your facial/vocal mood shifts"
            onClick={onToggleProactive}
            style={{ padding: '5px 9px', fontSize: '0.75rem', minBlockSize: '32px' }}
          >
            <Sparkles size={14} aria-hidden="true" />
            Mood Watch
          </button>

          <button
            type="button"
            className={`btn ${ttsEnabled ? 'btn-active' : ''}`}
            aria-pressed={ttsEnabled}
            aria-label={ttsEnabled ? 'Mute AI spoken voice' : 'Enable AI spoken voice'}
            onClick={onToggleTts}
            style={{ padding: '5px 9px', fontSize: '0.75rem', minBlockSize: '32px' }}
          >
            {ttsEnabled ? <Volume2 size={14} aria-hidden="true" /> : <VolumeX size={14} aria-hidden="true" />}
          </button>
        </div>
      </div>

      <div ref={listRef} className="chat-messages" aria-live="polite">
        {messages.map((msg) => {
          const msgUi = EMOTION_UI[msg.emotion];
          return (
            <article key={msg.id} className={`chat-bubble ${msg.role}`}>
              <div className="chat-meta">
                <span>
                  {msg.role === 'user'
                    ? 'You (Voice/Text)'
                    : msg.isProactive
                      ? 'EmotiSense AI · Mood Check-in'
                      : 'EmotiSense AI'}{' '}
                  · {msg.timestamp}
                </span>
                <span style={{ color: msgUi.color }}>
                  {msgUi.emoji} {msgUi.label} ({Math.round(msg.confidence * 100)}%)
                </span>
              </div>
              <div>{msg.text}</div>
            </article>
          );
        })}
        {awaitingReply && (
          <div className="chat-bubble assistant" style={{ color: 'var(--text-muted)' }}>
            Thinking with open-source AI + live emotion telemetry...
          </div>
        )}
      </div>

      <form className="chat-form" onSubmit={handleSubmit}>
        <label htmlFor="chat-input" className="visually-hidden">
          Type a message if preferred
        </label>
        <input
          id="chat-input"
          className="chat-input"
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Speak naturally or type a quick message..."
          autoComplete="off"
        />

        {speechSupported && (
          <button
            type="button"
            className={`btn ${voiceActive ? 'btn-active' : 'btn-danger'}`}
            aria-pressed={voiceActive}
            aria-label={voiceActive ? 'Mute voice conversation' : 'Resume voice conversation'}
            onClick={onToggleVoiceLoop}
          >
            {voiceActive ? <Mic size={16} aria-hidden="true" /> : <MicOff size={16} aria-hidden="true" />}
          </button>
        )}

        <button type="submit" className="btn btn-primary" aria-label="Send message">
          <Send size={16} aria-hidden="true" />
        </button>
      </form>
    </section>
  );
}
