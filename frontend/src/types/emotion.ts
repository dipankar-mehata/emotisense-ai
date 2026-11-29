export type AppLanguage = 'en' | 'hi';

export type EmotionLabel =
  | 'happy'
  | 'sad'
  | 'angry'
  | 'surprised'
  | 'fearful'
  | 'disgusted'
  | 'neutral';

export type EmotionScores = Record<EmotionLabel, number>;

export interface ModalityDetail {
  active: boolean;
  confidence: number;
  dominant: EmotionLabel;
  cues?: string[];
  scores: EmotionScores;
}

export interface MoodShiftEvent {
  from_emotion: EmotionLabel;
  to_emotion: EmotionLabel;
  source: string;
  confidence: number;
  cues: string[];
  time?: string;
}

export interface FusedState {
  dominant_emotion: EmotionLabel;
  confidence: number;
  scores: EmotionScores;
  modality_weights: {
    video: number;
    audio: number;
    text: number;
  };
  mood_shift?: MoodShiftEvent | null;
  active_cues?: string[];
  modalities: {
    video: ModalityDetail;
    audio: ModalityDetail;
    text: ModalityDetail;
  };
}

export interface VideoTelemetry {
  face_detected: boolean;
  bbox: { x: number; y: number; w: number; h: number } | null;
  dominant: EmotionLabel;
  confidence: number;
  inference_ms: number;
  engine: string;
  cues?: string[];
}

export interface AudioTelemetry {
  speech_detected: boolean;
  dominant: EmotionLabel;
  confidence: number;
  rms_energy: number;
  pitch_hz: number;
  spectral_centroid_hz: number;
  zero_crossing_rate: number;
  inference_ms: number;
  cues?: string[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  emotion: EmotionLabel;
  confidence: number;
  provider?: string;
  timestamp: string;
  isProactive?: boolean;
}

export interface TimelinePoint {
  time: string;
  emotion: EmotionLabel;
  confidence: number;
}

export const EMOTION_UI: Record<
  EmotionLabel,
  { label: string; labelHi: string; emoji: string; color: string; bg: string; note: string; noteHi: string }
> = {
  happy: {
    label: 'Happy',
    labelHi: 'खुश',
    emoji: '😊',
    color: '#2F5D50',
    bg: '#E8F0ED',
    note: 'You seem upbeat and at ease.',
    noteHi: 'आप खुश और सहज लग रहे हैं।',
  },
  sad: {
    label: 'Sad',
    labelHi: 'उदास',
    emoji: '😢',
    color: '#4F5D59',
    bg: '#EFECE6',
    note: 'You seem a little low — take your time.',
    noteHi: 'आप थोड़े उदास लग रहे हैं — आराम से बात करें।',
  },
  angry: {
    label: 'Frustrated',
    labelHi: 'गुस्सा',
    emoji: '😠',
    color: '#3B403E',
    bg: '#EFECE6',
    note: 'Sensing tension — want to talk it through?',
    noteHi: 'थोड़ा तनाव महसूस हो रहा है — क्या आप बात करना चाहेंगे?',
  },
  surprised: {
    label: 'Surprised',
    labelHi: 'हैरान',
    emoji: '😲',
    color: '#3A6B5C',
    bg: '#E8F0ED',
    note: 'Something caught your attention.',
    noteHi: 'कुछ दिलचस्प या अचानक हुआ लगता है।',
  },
  fearful: {
    label: 'Anxious',
    labelHi: 'चिंतित',
    emoji: '😨',
    color: '#575B57',
    bg: '#EFECE6',
    note: 'Sensing some worry — we can take it slow.',
    noteHi: 'थोड़ी चिंता लग रही है — हम आराम से बात कर सकते हैं।',
  },
  disgusted: {
    label: 'Uneasy',
    labelHi: 'असहज',
    emoji: '🤢',
    color: '#646B64',
    bg: '#EFECE6',
    note: 'You seem a bit uncomfortable right now.',
    noteHi: 'आप अभी थोड़े असहज लग रहे हैं।',
  },
  neutral: {
    label: 'Calm',
    labelHi: 'सामान्य',
    emoji: '😐',
    color: '#646762',
    bg: '#EFECE6',
    note: 'You look calm and centered.',
    noteHi: 'आप शांत और संतुलित लग रहे हैं।',
  },
};
