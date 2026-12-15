#include "loopfinder/chroma.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace loopfinder {

namespace {

// Build librosa-compatible chroma filterbank weights: filterbank[c * numFreqBins + k]
void buildChromaFilterbank(int numFreqBins, int sampleRate, int nFFT,
                           std::vector<float>& filterbank) {
    constexpr int kChroma = ChromaExtractor::NUM_CHROMA;
    filterbank.assign(static_cast<size_t>(kChroma) * numFreqBins, 0.0f);

    std::vector<float> frqBins(static_cast<size_t>(nFFT), 0.0f);
    const float a440 = 440.0f;
    const float a0   = a440 / 16.0f;
    for (int k = 1; k < nFFT; ++k) {
        float freq = (k * sampleRate) / static_cast<float>(nFFT);
        frqBins[static_cast<size_t>(k)] = kChroma * std::log2(freq / a0);
    }
    frqBins[0] = frqBins[1] - 1.5f * kChroma;

    std::vector<float> binWidths(static_cast<size_t>(nFFT), 1.0f);
    for (int k = 0; k < nFFT - 1; ++k) {
        binWidths[static_cast<size_t>(k)] =
            std::max(frqBins[static_cast<size_t>(k + 1)] - frqBins[static_cast<size_t>(k)], 1.0f);
    }

    for (int k = 0; k < numFreqBins; ++k) {
        float weights[kChroma];
        float norm2 = 0.0f;
        for (int c = 0; c < kChroma; ++c) {
            float d = frqBins[static_cast<size_t>(k)] - static_cast<float>(c);
            d = std::fmod(d + 6.0f + 10.0f * kChroma, static_cast<float>(kChroma)) - 6.0f;
            float ratio = 2.0f * d / binWidths[static_cast<size_t>(k)];
            float w = std::exp(-0.5f * ratio * ratio);
            weights[c] = w;
            norm2 += w * w;
        }

        float invNorm = (norm2 > 1e-20f) ? 1.0f / std::sqrt(norm2) : 0.0f;
        float octave = frqBins[static_cast<size_t>(k)] / kChroma;
        float octArg = (octave - 5.0f) * 0.5f;
        float octaveWeight = std::exp(-0.5f * octArg * octArg);

        for (int c = 0; c < kChroma; ++c) {
            int target = (c + kChroma - 3) % kChroma;
            float w = weights[c] * invNorm * octaveWeight;
            if (w > 1e-12f) {
                filterbank[static_cast<size_t>(target) * numFreqBins + k] = w;
            }
        }
    }
}

} // namespace

void ChromaExtractor::extractFlat(const float* powerSpec, int numFreqBins, int numFrames,
                                  int sampleRate, int nFFT,
                                  std::vector<float>& chromagram) {
    numFreqBins_ = numFreqBins;
    numFrames_   = numFrames;
    chromagram.assign(static_cast<size_t>(numFrames) * NUM_CHROMA, 0.0f);
    if (!powerSpec || numFreqBins <= 0 || numFrames <= 0) return;

    std::vector<float> filterbank;
    buildChromaFilterbank(numFreqBins, sampleRate, nFFT, filterbank);

    // Compact non-zero weights per chroma bin for fast dot products
    struct SparseEntry {
        int   bin;
        float weight;
    };
    std::vector<SparseEntry> sparseRows[NUM_CHROMA];
    for (int c = 0; c < NUM_CHROMA; ++c) {
        sparseRows[c].reserve(static_cast<size_t>(numFreqBins) / 3);
        const float* row = filterbank.data() + static_cast<size_t>(c) * numFreqBins;
        for (int k = 0; k < numFreqBins; ++k) {
            if (row[k] > 0.0f) {
                sparseRows[c].push_back({k, row[k]});
            }
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < numFrames; ++t) {
        const float* spec = powerSpec + static_cast<size_t>(t) * numFreqBins;
        float* dst = chromagram.data() + static_cast<size_t>(t) * NUM_CHROMA;
        float maxVal = 0.0f;

        for (int c = 0; c < NUM_CHROMA; ++c) {
            float sum = 0.0f;
            for (const auto& entry : sparseRows[c]) {
                sum += entry.weight * spec[entry.bin];
            }
            dst[c] = sum;
            if (sum > maxVal) maxVal = sum;
        }

        // librosa.feature.chroma_stft defaults to infinity-norm normalization
        if (maxVal > 1e-10f) {
            float invMax = 1.0f / maxVal;
            for (int c = 0; c < NUM_CHROMA; ++c)
                dst[c] *= invMax;
        }
    }
}

void ChromaExtractor::extract(const std::vector<std::vector<float>>& powerSpec,
                              int sampleRate, int nFFT,
                              std::vector<std::vector<float>>& chromagram) {
    if (powerSpec.empty() || powerSpec[0].empty()) {
        chromagram.clear();
        return;
    }
    int nBins   = static_cast<int>(powerSpec.size());
    int nFrames = static_cast<int>(powerSpec[0].size());

    std::vector<float> powerFlat(static_cast<size_t>(nFrames) * nBins);
    for (int t = 0; t < nFrames; ++t) {
        float* dst = powerFlat.data() + static_cast<size_t>(t) * nBins;
        for (int k = 0; k < nBins; ++k)
            dst[k] = powerSpec[k][t];
    }

    std::vector<float> chromaFlat;
    extractFlat(powerFlat.data(), nBins, nFrames, sampleRate, nFFT, chromaFlat);

    chromagram.assign(NUM_CHROMA, std::vector<float>(nFrames, 0.0f));
    for (int t = 0; t < nFrames; ++t) {
        const float* src = chromaFlat.data() + static_cast<size_t>(t) * NUM_CHROMA;
        for (int c = 0; c < NUM_CHROMA; ++c)
            chromagram[c][t] = src[c];
    }
}

} // namespace loopfinder
