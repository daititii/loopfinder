#pragma once

#include <vector>

namespace loopfinder {

// Self-contained beat & tempo tracker (Ellis DP beat tracking + autocorrelation tempo),
// zero external dependencies (replaces aubio).
class BeatDetector {
public:
    BeatDetector() = default;
    ~BeatDetector() = default;

    bool init(int hopSize, int sampleRate);

    // Direct detection from precomputed 1D spectral-flux curve (used by fused STFT pass).
    bool detectFromFlux(const std::vector<float>& flux, int sampleRate,
                        std::vector<int>& beatFrames, float& bpm) const;

    // Direct detection from already-computed frame-major STFT power spectrum:
    // powerSpec[frame * numFreqBins + bin]. Zero extra FFT overhead.
    bool detectFromPowerSpec(const float* powerSpec, int numFreqBins, int numFrames,
                             int sampleRate, int nFFT,
                             std::vector<int>& beatFrames, float& bpm) const;

    // Convenience overload from mono PCM (computes STFT internally).
    bool detect(const float* monoSignal, int signalLen,
                std::vector<int>& beatFrames, float& bpm) const;

    int hopSize_    = 512;
    int sampleRate_ = 44100;
};

} // namespace loopfinder
