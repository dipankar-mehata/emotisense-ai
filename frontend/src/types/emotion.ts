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
  { label: string; emoji: string; color: string; bg: string }
> = {
  happy: { label: 'Happy', emoji: '😊', color: '#22c55e', bg: 'rgba(34, 197, 94, 0.16)' },
  sad: { label: 'Sad', emoji: '😢', color: '#3b82f6', bg: 'rgba(59, 130, 246, 0.16)' },
  angry: { label: 'Angry', emoji: '😠', color: '#ef4444', bg: 'rgba(239, 68, 68, 0.16)' },
  surprised: { label: 'Surprised', emoji: '😲', color: '#f59e0b', bg: 'rgba(245, 158, 11, 0.16)' },
  fearful: { label: 'Fearful', emoji: '😨', color: '#a855f7', bg: 'rgba(168, 85, 247, 0.16)' },
  disgusted: { label: 'Disgusted', emoji: '🤢', color: '#84cc16', bg: 'rgba(132, 204, 22, 0.16)' },
  neutral: { label: 'Neutral', emoji: '😐', color: '#94a3b8', bg: 'rgba(148, 163, 184, 0.16)' },
};
