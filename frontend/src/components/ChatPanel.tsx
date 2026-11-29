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
import { EMOTION_UI, type AppLanguage, type ChatMessage, type EmotionLabel } from '../types/emotion';

interface ChatPanelProps {
  messages: ChatMessage[];
  awaitingReply: boolean;
  currentEmotion: EmotionLabel;
  llmProvider: string;
  language: AppLanguage;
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

const QUICK_PROMPTS: Record<AppLanguage, string[]> = {
  en: ['How am I looking right now?', 'Explain how your fusion works.', 'Feeling stressed about deadlines!'],
  hi: ['नमस्ते! आज मैं बहुत खुश हूँ!', 'मेरा मूड अभी कैसा लग रहा है?', 'परीक्षा की थोड़ी टेंशन हो रही है।'],
};

export function ChatPanel({
  messages,
  awaitingReply,
  currentEmotion,
  llmProvider,
  language,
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

      {/* Interactive Voice Companion Bar */}
      <div className="voice-orb-bar">
        <button
          type="button"
          className={`voice-orb ${!voiceActive && !aiSpeaking ? 'paused' : ''} ${listening || aiSpeaking ? 'pulsing' : ''}`}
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
            <Square size={16} aria-hidden="true" />
          ) : (
            <AudioLines size={20} aria-hidden="true" />
          )}
        </button>

        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontWeight: 600, fontSize: '0.88rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <span>{orbState}</span>
            <span style={{ color: 'var(--accent)', fontSize: '0.82rem', fontWeight: 500 }}>
              · {ui.emoji} {language === 'hi' ? ui.labelHi : ui.label}
            </span>
          </div>
          <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
            {interimText
              ? `Hearing: "${interimText}"`
              : speechSupported
                ? 'Speak freely — I will reply when you pause.'
                : 'Type a message below to talk.'}
          </div>
        </div>

        <div style={{ display: 'flex', gap: 6 }}>
          <button
            type="button"
            className={`btn ${proactiveMode ? 'btn-active' : ''}`}
            aria-pressed={proactiveMode}
            title="Proactively check in when your mood shifts"
            onClick={onToggleProactive}
            style={{ padding: '5px 9px', fontSize: '0.75rem', minBlockSize: '32px' }}
          >
            <Sparkles size={14} aria-hidden="true" />
            Check-ins
          </button>

          <button
            type="button"
            className={`btn ${ttsEnabled ? 'btn-active' : ''}`}
            aria-pressed={ttsEnabled}
            aria-label={ttsEnabled ? 'Mute spoken voice' : 'Enable spoken voice'}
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
                    ? 'You'
                    : msg.isProactive
                      ? 'EmotiSense · Check-in'
                      : 'EmotiSense'}{' '}
                  · {msg.timestamp}
                </span>
                <span>
                  {msgUi.emoji} {language === 'hi' ? msgUi.labelHi : msgUi.label}
                </span>
              </div>
              <div>{msg.text}</div>
            </article>
          );
        })}
        {awaitingReply && (
          <div className="chat-bubble assistant" style={{ color: 'var(--text-muted)' }}>
            Listening &amp; thinking...
          </div>
        )}
      </div>

      <div className="quick-prompts" aria-label="Sample prompts">
        {QUICK_PROMPTS[language].map((prompt) => (
          <button
            key={prompt}
            type="button"
            className="chip-btn"
            onClick={() => onSendMessage(prompt)}
          >
            {prompt}
          </button>
        ))}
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
          placeholder={
            language === 'hi'
              ? 'हिन्दी / Hinglish में बोलें या यहाँ लिखें...'
              : 'Speak naturally or type a quick message...'
          }
          autoComplete="off"
        />

        {speechSupported && (
          <button
            type="button"
            className={`btn ${voiceActive ? 'btn-active' : ''}`}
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
