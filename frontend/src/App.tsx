import { useCallback, useRef, useState } from 'react';
import { BookOpen, BrainCircuit, Play, RotateCcw } from 'lucide-react';
import { ArchitectureDrawer } from './components/ArchitectureDrawer';
import { ChatPanel } from './components/ChatPanel';
import { ModalityPanel } from './components/ModalityPanel';
import { VideoPanel } from './components/VideoPanel';
import { useEmotionStream } from './hooks/useEmotionStream';
import { useRealtimeVoice } from './hooks/useSpeechInput';
import { EMOTION_UI } from './types/emotion';

export default function App() {
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [archOpen, setArchOpen] = useState(false);

  const speakRef = useRef<(text: string, enabled: boolean) => void>(() => undefined);
  const ttsRef = useRef(ttsEnabled);
  ttsRef.current = ttsEnabled;

  const handleAssistantReply = useCallback((replyText: string) => {
    speakRef.current(replyText, ttsRef.current);
  }, []);

  const stream = useEmotionStream(handleAssistantReply);
  const voice = useRealtimeVoice(stream.sendChatMessage);
  speakRef.current = voice.speakReply;

  const handleEnableAll = async () => {
    await Promise.all([stream.startCamera(), stream.startMic()]);
    voice.enableVoiceLoop();
  };

  const domUi = EMOTION_UI[stream.fusedState.dominant_emotion];

  return (
    <div
      className="app-shell"
      style={{
        ['--emotion-glow' as string]: domUi.color,
      }}
    >
      <header className="top-header">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">
            <BrainCircuit size={22} />
          </div>
          <div>
            <h1>EmotiSense AI</h1>
            <p>Auto-Live Video + Audio + Real-Time Open-Source Voice Companion</p>
          </div>
        </div>

        <div className="header-actions">
          <span className="status-pill" aria-live="polite">
            <span
              className="status-dot"
              style={{ background: stream.connected ? '#22c55e' : '#f59e0b' }}
            />
            {stream.connected ? `Live (${stream.videoEngine})` : 'Connecting...'}
          </span>

          {(stream.needsGesture || !stream.cameraOn || !stream.micOn) && (
            <button type="button" className="btn btn-primary" onClick={handleEnableAll}>
              <Play size={16} aria-hidden="true" />
              Activate Live Session
            </button>
          )}

          <button type="button" className="btn" onClick={() => setArchOpen(true)}>
            <BookOpen size={16} aria-hidden="true" />
            How It Works
          </button>

          <button type="button" className="btn" onClick={stream.resetSession}>
            <RotateCcw size={16} aria-hidden="true" />
            Reset
          </button>
        </div>
      </header>

      <main className="main-grid">
        <VideoPanel
          cameraOn={stream.cameraOn}
          micOn={stream.micOn}
          mediaError={stream.mediaError}
          videoElRef={stream.videoElRef}
          analyserRef={stream.analyserRef}
          videoTelemetry={stream.videoTelemetry}
          audioTelemetry={stream.audioTelemetry}
          onToggleCamera={stream.cameraOn ? stream.stopCamera : stream.startCamera}
          onToggleMic={stream.micOn ? stream.stopMic : stream.startMic}
          onCalibrate={stream.calibrateNeutral}
        />

        <ModalityPanel
          fusedState={stream.fusedState}
          timeline={stream.timeline}
          moodShifts={stream.moodShifts}
        />

        <ChatPanel
          messages={stream.messages}
          awaitingReply={stream.awaitingReply}
          currentEmotion={stream.fusedState.dominant_emotion}
          llmProvider={stream.llmProvider}
          ttsEnabled={ttsEnabled}
          proactiveMode={stream.proactiveMode}
          speechSupported={voice.supported}
          voiceActive={voice.voiceActive}
          listening={voice.listening}
          aiSpeaking={voice.aiSpeaking}
          interimText={voice.interimText}
          onToggleTts={() => setTtsEnabled((v) => !v)}
          onToggleProactive={stream.toggleProactiveMode}
          onToggleVoiceLoop={voice.voiceActive ? voice.disableVoiceLoop : voice.enableVoiceLoop}
          onInterruptSpeech={voice.interruptSpeech}
          onSendMessage={stream.sendChatMessage}
        />
      </main>

      <ArchitectureDrawer
        open={archOpen}
        videoEngine={stream.videoEngine}
        onClose={() => setArchOpen(false)}
      />
    </div>
  );
}
