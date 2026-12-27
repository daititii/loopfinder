#pragma once

#include <vector>

namespace loopfinder {

class ChromaExtractor {
public:
    static constexpr int NUM_CHROMA = 12;

    struct SparseEntry {
        int   bin;
        float weight;
    };

    struct Filterbank {
        std::vector<SparseEntry> rows[NUM_CHROMA];
    };

    static void buildFilterbank(int numFreqBins, int sampleRate, int nFFT, Filterbank& fb);

    // Extract single frame L-inf normalized 12-dim chroma from power spectrum row [0..numFreqBins-1]
    static void extractFrame(const Filterbank& fb, const float* spec, float* outChroma12);

    void extract(const std::vector<std::vector<float>>& powerSpec,
                 int sampleRate, int nFFT,
                 std::vector<std::vector<float>>& chromagram);

    // Frame-major input powerSpec[frame * numFreqBins + bin]
    // Frame-major output chromagram[frame * 12 + c]
    void extractFlat(const float* powerSpec, int numFreqBins, int numFrames,
                     int sampleRate, int nFFT,
                     std::vector<float>& chromagram);

    int numFrames() const { return numFrames_; }

private:
    int numFreqBins_ = 0;
    int numFrames_   = 0;
};

} // namespace loopfinder
