#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Returns the version of the C++ native emotion engine.
const char* engine_version();

// Fuses 7-class emotion probability vectors from text, audio, and video.
// Order of emotions:
// 0: angry, 1: disgust, 2: fear, 3: happy, 4: sad, 5: surprise, 6: neutral
// Weights are normalized internally. out_probs must have length 7.
// Returns the index of the dominant emotion (0..6), and writes confidence,
// valence (-1..1), and arousal (0..1) if pointers are non-null.
int fuse_emotions(
    const double* text_probs, double text_weight,
    const double* audio_probs, double audio_weight,
    const double* video_probs, double video_weight,
    double* out_probs,
    double* out_confidence,
    double* out_valence,
    double* out_arousal
);

// Extracts basic acoustic features from float32 PCM samples.
// Writes RMS energy and zero-crossing rate (ZCR).
void extract_audio_features(
    const float* samples,
    int num_samples,
    double* out_rms,
    double* out_zcr
);

// Computes mean brightness (0..255) and contrast (std dev) from an 8-bit grayscale buffer.
void compute_image_stats(
    const unsigned char* gray_pixels,
    int num_pixels,
    double* out_mean,
    double* out_std
);

#ifdef __cplusplus
}
#endif
