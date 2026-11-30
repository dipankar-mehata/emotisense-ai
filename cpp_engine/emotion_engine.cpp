#include "emotion_engine.hpp"
#include <algorithm>
#include <cmath>

namespace {
constexpr int NUM_EMOTIONS = 7;

// Valence and arousal coordinates for:
// angry, disgust, fear, happy, sad, surprise, neutral
constexpr double VALENCE_MAP[NUM_EMOTIONS] = {-0.7, -0.6, -0.65, 0.85, -0.75, 0.35, 0.0};
constexpr double AROUSAL_MAP[NUM_EMOTIONS] = {0.85, 0.55, 0.80, 0.75, 0.25, 0.85, 0.20};
}  // namespace

extern "C" {

const char* engine_version() {
    return "EmotiSense-C++17-v1.0.0";
}

int fuse_emotions(
    const double* text_probs, double text_weight,
    const double* audio_probs, double audio_weight,
    const double* video_probs, double video_weight,
    double* out_probs,
    double* out_confidence,
    double* out_valence,
    double* out_arousal
) {
    if (!out_probs) return 6;  // neutral fallback

    double total_w = 0.0;
    if (text_probs && text_weight > 0.0) total_w += text_weight;
    if (audio_probs && audio_weight > 0.0) total_w += audio_weight;
    if (video_probs && video_weight > 0.0) total_w += video_weight;

    if (total_w <= 0.0) {
        for (int i = 0; i < NUM_EMOTIONS; ++i) out_probs[i] = (i == 6) ? 1.0 : 0.0;
        if (out_confidence) *out_confidence = 1.0;
        if (out_valence) *out_valence = 0.0;
        if (out_arousal) *out_arousal = 0.2;
        return 6;
    }

    double sum = 0.0;
    for (int i = 0; i < NUM_EMOTIONS; ++i) {
        double val = 0.0;
        if (text_probs && text_weight > 0.0) val += text_probs[i] * text_weight;
        if (audio_probs && audio_weight > 0.0) val += audio_probs[i] * audio_weight;
        if (video_probs && video_weight > 0.0) val += video_probs[i] * video_weight;
        val /= total_w;
        out_probs[i] = std::max(0.0, val);
        sum += out_probs[i];
    }

    int best_idx = 6;
    double best_val = -1.0;
    double valence = 0.0;
    double arousal = 0.0;

    for (int i = 0; i < NUM_EMOTIONS; ++i) {
        if (sum > 0.0) {
            out_probs[i] /= sum;
        } else {
            out_probs[i] = (i == 6) ? 1.0 : 0.0;
        }
        if (out_probs[i] > best_val) {
            best_val = out_probs[i];
            best_idx = i;
        }
        valence += out_probs[i] * VALENCE_MAP[i];
        arousal += out_probs[i] * AROUSAL_MAP[i];
    }

    if (out_confidence) *out_confidence = best_val;
    if (out_valence) *out_valence = valence;
    if (out_arousal) *out_arousal = arousal;
    return best_idx;
}

void extract_audio_features(
    const float* samples,
    int num_samples,
    double* out_rms,
    double* out_zcr
) {
    if (!samples || num_samples <= 0) {
        if (out_rms) *out_rms = 0.0;
        if (out_zcr) *out_zcr = 0.0;
        return;
    }

    double sq_sum = 0.0;
    int zero_crossings = 0;
    for (int i = 0; i < num_samples; ++i) {
        double s = static_cast<double>(samples[i]);
        sq_sum += s * s;
        if (i > 0) {
            bool prev_pos = samples[i - 1] >= 0.0f;
            bool curr_pos = samples[i] >= 0.0f;
            if (prev_pos != curr_pos) {
                ++zero_crossings;
            }
        }
    }

    if (out_rms) *out_rms = std::sqrt(sq_sum / static_cast<double>(num_samples));
    if (out_zcr) {
        *out_zcr = (num_samples > 1)
            ? static_cast<double>(zero_crossings) / static_cast<double>(num_samples - 1)
            : 0.0;
    }
}

void compute_image_stats(
    const unsigned char* gray_pixels,
    int num_pixels,
    double* out_mean,
    double* out_std
) {
    if (!gray_pixels || num_pixels <= 0) {
        if (out_mean) *out_mean = 0.0;
        if (out_std) *out_std = 0.0;
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < num_pixels; ++i) {
        sum += static_cast<double>(gray_pixels[i]);
    }
    double mean = sum / static_cast<double>(num_pixels);

    double var_sum = 0.0;
    for (int i = 0; i < num_pixels; ++i) {
        double diff = static_cast<double>(gray_pixels[i]) - mean;
        var_sum += diff * diff;
    }
    double std_dev = std::sqrt(var_sum / static_cast<double>(num_pixels));

    if (out_mean) *out_mean = mean;
    if (out_std) *out_std = std_dev;
}

}  // extern "C"
