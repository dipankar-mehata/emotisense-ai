import { useCallback, useRef, useState } from 'react';
import { BookOpen, BrainCircuit, Languages, Play, RotateCcw } from 'lucide-react';
import { ArchitectureDrawer } from './components/ArchitectureDrawer';
import { ChatPanel } from './components/ChatPanel';
import { ModalityPanel } from './components/ModalityPanel';
import { VideoPanel } from './components/VideoPanel';
import { useEmotionStream } from './hooks/useEmotionStream';
import { useRealtimeVoice } from './hooks/useSpeechInput';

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
  const voice = useRealtimeVoice(stream.language, stream.sendChatMessage);
  speakRef.current = voice.speakReply;

  const handleEnableAll = async () => {
    await Promise.all([stream.startCamera(), stream.startMic()]);
    voice.enableVoiceLoop();
  };

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">
            <BrainCircuit size={20} />
          </div>
          <div>
            <h1>EmotiSense</h1>
            <p>
              {stream.language === 'hi'
                ? 'आपके भाव समझने वाला शांत और सहज साथी'
                : 'A calm, multimodal space to check in with how you feel'}
            </p>
          </div>
        </div>

        <div className="header-actions">
          <span className="status-pill" aria-live="polite">
            <span className={`status-dot ${stream.connected ? 'live' : ''}`} />
            {stream.connected ? 'Live' : 'Connecting...'}
          </span>

          <button
            type="button"
            className={`btn ${stream.language === 'hi' ? 'btn-active' : ''}`}
            onClick={() => stream.changeLanguage(stream.language === 'en' ? 'hi' : 'en')}
            title="Switch Language (English / Hindi)"
          >
            <Languages size={15} aria-hidden="true" />
            {stream.language === 'hi' ? 'हिन्दी' : 'English'}
          </button>

          {(stream.needsGesture || !stream.cameraOn || !stream.micOn) && (
            <button type="button" className="btn btn-primary" onClick={handleEnableAll}>
              <Play size={15} aria-hidden="true" />
              {stream.language === 'hi' ? 'शुरू करें' : 'Start Session'}
            </button>
          )}

          <button type="button" className="btn" onClick={() => setArchOpen(true)}>
            <BookOpen size={15} aria-hidden="true" />
            {stream.language === 'hi' ? 'जानकारी' : 'How It Works'}
          </button>

          <button type="button" className="btn btn-subtle" onClick={stream.resetSession}>
            <RotateCcw size={15} aria-hidden="true" />
            {stream.language === 'hi' ? 'रीसेट' : 'Reset'}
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
          language={stream.language}
        />

        <ChatPanel
          messages={stream.messages}
          awaitingReply={stream.awaitingReply}
          currentEmotion={stream.fusedState.dominant_emotion}
          llmProvider={stream.llmProvider}
          language={stream.language}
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
