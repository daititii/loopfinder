#pragma once

#include <vector>
#include "loopfinder/common.h"

namespace loopfinder {

class LoopFinder {
public:
    struct Config {
        float minDurationMultiplier  = 0.35f;
        float minLoopDurationSec     = 0.0f;
        float maxLoopDurationSec     = 0.0f;
        int   topN                   = 5;
        int   nFFT                   = 2048;
        int   hopSize                = 512;
        // 0 = aubio beats + spectral-flux onset peaks only.
        // >0 = additionally overlay a frame grid every N frames (default 4 prevents
        //      missing true loop points due to aubio beat-phase jitter).
        int   candidateFrameStep     = 4;
        bool  useHPSS                = false;
        bool  prioritizeDuration     = true;
        // Sub-frame FFT phase alignment + multi-channel minimum-crackle refinement.
        bool  enableTransitionRefine = true;
    };

    LoopFinder() = default;

    // Preferred entry point: uses mono trimmed audio for analysis and original
    // multi-channel playbackSamples for seamless transition refinement.
    // Returned loopStart / loopEnd are exact sample indices in the original file.
    std::vector<LoopPoint> analyze(const PCMData& audio, const Config& config);

    // In-memory interleaved float32 PCM entry point (zero-copy for playback buffer).
    // Returned loopStart / loopEnd are exact sample frame indices relative to pcm start.
    std::vector<LoopPoint> analyzePCM(const float* interleavedPcm, int64_t numFrames,
                                      int sampleRate, int channels,
                                      const Config& config);

    // Legacy entry point: analyzes mono signal directly (no multi-channel data).
    // Returned loopStart / loopEnd are relative to monoSignal.
    std::vector<LoopPoint> analyze(const float* monoSignal, int signalLen,
                                   int sampleRate, const Config& config);

private:
    std::vector<LoopPoint> analyzeImpl(const float* monoSignal, int signalLen,
                                       const float* playbackInterleaved,
                                       int64_t playbackFrames, int playbackChannels,
                                       int64_t trimStart, int sampleRate,
                                       const Config& config);

    void findCandidatePairs(const std::vector<float>& chromaFlat, int numFrames,
                            const std::vector<float>& framePeakDb,
                            const std::vector<int>& beats,
                            int minLoopFrames, int maxLoopFrames,
                            float noteDevThreshold, float maxLoudnessDiffDb,
                            std::vector<LoopPoint>& candidates);

    void scoreCandidates(const std::vector<float>& chromaFlat, int numFrames,
                         const std::vector<double>& loudnessCsum,
                         float bpm, int hopSize, int sampleRate,
                         std::vector<LoopPoint>& candidates);

    void prioritizeDuration(std::vector<LoopPoint>& candidates);

    static float dotProduct12(const float* a, const float* b);
    static float vectorNorm12(const float* v);
    static void  geometricWeights(int len, float* weights, float start, float stop);
};

} // namespace loopfinder
