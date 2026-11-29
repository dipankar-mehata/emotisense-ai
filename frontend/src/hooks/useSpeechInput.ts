import { useCallback, useEffect, useRef, useState } from 'react';
import type { AppLanguage } from '../types/emotion';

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

export function useRealtimeVoice(
  language: AppLanguage,
  onFinalTranscript: (text: string) => void
) {
  const [voiceActive, setVoiceActive] = useState(true);
  const [listening, setListening] = useState(false);
  const [aiSpeaking, setAiSpeaking] = useState(false);
  const [interimText, setInterimText] = useState('');

  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const wantListeningRef = useRef<boolean>(true);
  const aiSpeakingRef = useRef<boolean>(false);
  const langRef = useRef<AppLanguage>(language);
  langRef.current = language;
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
      rec.lang = langRef.current === 'hi' ? 'hi-IN' : 'en-US';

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

  // Restart recognizer cleanly when language toggles English <-> Hindi
  useEffect(() => {
    if (!SpeechCtor || !wantListeningRef.current || aiSpeakingRef.current) return;
    if (recognitionRef.current) {
      stopRecognizer();
      const t = window.setTimeout(() => startRecognizer(), 220);
      return () => window.clearTimeout(t);
    }
  }, [language, SpeechCtor, startRecognizer, stopRecognizer]);

  const speakReply = useCallback(
    (text: string, enabled: boolean) => {
      if (!enabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();

      // Pause voice recognition briefly while AI speaks so it doesn't hear itself
      aiSpeakingRef.current = true;
      setAiSpeaking(true);
      stopRecognizer();

      const hasDevanagari = /[\u0900-\u097F]/.test(text);
      const targetLang = hasDevanagari || langRef.current === 'hi' ? 'hi-IN' : 'en-US';
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = targetLang;
      utterance.rate = 1.02;
      utterance.pitch = 1.0;

      const voices = window.speechSynthesis.getVoices();
      const prefix = targetLang.slice(0, 2).toLowerCase();
      const matchedVoice =
        voices.find((v) => v.lang.toLowerCase() === targetLang.toLowerCase()) ||
        voices.find((v) => v.lang.toLowerCase().startsWith(prefix));
      if (matchedVoice) {
        utterance.voice = matchedVoice;
      }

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
