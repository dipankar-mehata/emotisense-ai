import { useCallback, useEffect, useRef, useState } from 'react';

interface SpeechRecognitionInstance {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionResultEvent) => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

interface SpeechRecognitionResultEvent {
  resultIndex: number;
  results: {
    length: number;
    [idx: number]: {
      isFinal: boolean;
      [alt: number]: { transcript: string };
    };
  };
}

export function useRealtimeVoice(onFinalTranscript: (text: string) => void) {
  const [voiceActive, setVoiceActive] = useState(true);
  const [listening, setListening] = useState(false);
  const [aiSpeaking, setAiSpeaking] = useState(false);
  const [interimText, setInterimText] = useState('');

  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const wantListeningRef = useRef<boolean>(true);
  const aiSpeakingRef = useRef<boolean>(false);
  const callbackRef = useRef(onFinalTranscript);
  callbackRef.current = onFinalTranscript;

  const SpeechCtor =
    typeof window !== 'undefined'
      ? ((window as unknown as Record<string, unknown>).SpeechRecognition ||
          (window as unknown as Record<string, unknown>).webkitSpeechRecognition) as
          | (new () => SpeechRecognitionInstance)
          | undefined
      : undefined;

  const supported = Boolean(SpeechCtor);

  const startRecognizer = useCallback(() => {
    if (!SpeechCtor || !wantListeningRef.current || aiSpeakingRef.current) return;
    if (recognitionRef.current) return;

    try {
      const rec = new SpeechCtor();
      rec.continuous = true;
      rec.interimResults = true;
      rec.lang = 'en-US';

      rec.onresult = (event) => {
        if (aiSpeakingRef.current) return;
        let interim = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const res = event.results[i];
          const transcript = res[0]?.transcript || '';
          if (res.isFinal) {
            const cleaned = transcript.trim();
            if (cleaned) {
              callbackRef.current(cleaned);
            }
            setInterimText('');
          } else {
            interim += transcript;
          }
        }
        setInterimText(interim);
      };

      rec.onerror = (evt) => {
        recognitionRef.current = null;
        setListening(false);
        // If browser blocked mic without gesture or user denied, pause auto-loop cleanly
        if (evt?.error === 'not-allowed' || evt?.error === 'service-not-allowed') {
          wantListeningRef.current = false;
          setVoiceActive(false);
        }
      };

      rec.onend = () => {
        recognitionRef.current = null;
        setListening(false);
        // Continuously re-arm hands-free voice loop while active and AI isn't speaking
        if (wantListeningRef.current && !aiSpeakingRef.current) {
          window.setTimeout(() => startRecognizer(), 260);
        }
      };

      recognitionRef.current = rec;
      rec.start();
      setListening(true);
    } catch {
      recognitionRef.current = null;
      setListening(false);
    }
  }, [SpeechCtor]);

  const stopRecognizer = useCallback(() => {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // Ignore stop errors
      }
      recognitionRef.current = null;
    }
    setListening(false);
    setInterimText('');
  }, []);

  const enableVoiceLoop = useCallback(() => {
    wantListeningRef.current = true;
    setVoiceActive(true);
    startRecognizer();
  }, [startRecognizer]);

  const disableVoiceLoop = useCallback(() => {
    wantListeningRef.current = false;
    setVoiceActive(false);
    stopRecognizer();
  }, [stopRecognizer]);

  const interruptSpeech = useCallback(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    aiSpeakingRef.current = false;
    setAiSpeaking(false);
    if (wantListeningRef.current) {
      startRecognizer();
    }
  }, [startRecognizer]);

  const speakReply = useCallback(
    (text: string, enabled: boolean) => {
      if (!enabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();

      // Pause voice recognition briefly while AI speaks so it doesn't hear itself
      aiSpeakingRef.current = true;
      setAiSpeaking(true);
      stopRecognizer();

      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.03;
      utterance.pitch = 1.0;

      const finish = () => {
        aiSpeakingRef.current = false;
        setAiSpeaking(false);
        if (wantListeningRef.current) {
          window.setTimeout(() => startRecognizer(), 280);
        }
      };

      utterance.onend = finish;
      utterance.onerror = finish;
      window.speechSynthesis.speak(utterance);
    },
    [startRecognizer, stopRecognizer]
  );

  // Auto-start hands-free realtime voice recognition on mount
  useEffect(() => {
    const t = window.setTimeout(() => {
      if (wantListeningRef.current) startRecognizer();
    }, 600);
    return () => {
      window.clearTimeout(t);
      wantListeningRef.current = false;
      stopRecognizer();
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, [startRecognizer, stopRecognizer]);

  return {
    supported,
    voiceActive,
    listening,
    aiSpeaking,
    interimText,
    enableVoiceLoop,
    disableVoiceLoop,
    interruptSpeech,
    speakReply,
  };
}
