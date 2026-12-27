#pragma once

#include "loopfinder/common.h"

namespace loopfinder {

class AudioDecoder {
public:
    AudioDecoder() = default;
    ~AudioDecoder();

    bool decode(const char* filepath, PCMData& out);

    // Fused downmix + peak detection + block-RMS silence trim + normalization.
    // Shared by file decoding and in-memory PCM entry (zero copy of interleaved input).
    static void prepareMonoFromInterleaved(const float* interleaved, int64_t numFrames,
                                           int channels, std::vector<float>& outMono,
                                           int64_t& outTrimStart);

    static void normalize(std::vector<float>& samples);
    static void trimSilence(std::vector<float>& samples, int64_t& trimStart);

private:
    static AudioFormat detectFormat(const char* filepath);

    bool decodeWAV(const char* path, PCMData& out);
    bool decodeFLAC(const char* path, PCMData& out);
    bool decodeMP3(const char* path, PCMData& out);
    bool decodeOGG(const char* path, PCMData& out);

    void finalizeFromInterleaved(std::vector<float>&& interleaved,
                                 int sampleRate, int channels,
                                 int64_t numFrames, PCMData& out);
};

} // namespace loopfinder
