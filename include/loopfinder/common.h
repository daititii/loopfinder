#pragma once

#include <cstdint>
#include <vector>

namespace loopfinder {

struct PCMData {
    std::vector<float> samples;          // mono, normalized [-1, 1], silence-trimmed for analysis
    std::vector<float> playbackSamples;  // interleaved [frame * numChannels + ch], original untrimmed audio
    int     sampleRate = 0;
    int     numChannels = 0;
    int64_t totalSamples = 0;            // original total frames before trim
    int64_t trimStart = 0;               // offset in original frames where trimmed audio starts
};

struct LoopPoint {
    int64_t loopStart     = 0;    // in samples (relative to original, not trimmed)
    int64_t loopEnd       = 0;    // in samples (relative to original, not trimmed)
    int     loopStartFrame = 0;   // analysis frame before sample conversion
    int     loopEndFrame   = 0;   // analysis frame before sample conversion
    float   noteDiff      = 0.0f;
    float   loudnessDiff  = 0.0f;
    float   score         = 0.0f;
};

struct STFTResult {
    std::vector<std::vector<float>> magnitude;   // [freqBin][frame]
    int numFreqBins = 0;
    int numFrames   = 0;
    int hopSize     = 512;
    int nFFT        = 2048;
};

enum class AudioFormat {
    WAV,
    FLAC,
    MP3,
    OGG,
    UNKNOWN
};

} // namespace loopfinder
