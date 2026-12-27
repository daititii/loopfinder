#include "loopfinder/chroma.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace loopfinder {

void ChromaExtractor::buildFilterbank(int numFreqBins, int sampleRate, int nFFT, Filterbank& fb) {
    for (int c = 0; c < NUM_CHROMA; ++c) {
        fb.rows[c].clear();
        fb.rows[c].reserve(static_cast<size_t>(numFreqBins) / 3);
    }
    if (numFreqBins <= 0 || sampleRate <= 0 || nFFT <= 0) return;

    std::vector<float> frqBins(static_cast<size_t>(nFFT), 0.0f);
    const float a440 = 440.0f;
    const float a0   = a440 / 16.0f;
    for (int k = 1; k < nFFT; ++k) {
        float freq = (k * sampleRate) / static_cast<float>(nFFT);
        frqBins[static_cast<size_t>(k)] = NUM_CHROMA * std::log2(freq / a0);
    }
    frqBins[0] = frqBins[1] - 1.5f * NUM_CHROMA;

    std::vector<float> binWidths(static_cast<size_t>(nFFT), 1.0f);
    for (int k = 0; k < nFFT - 1; ++k) {
        binWidths[static_cast<size_t>(k)] =
            std::max(frqBins[static_cast<size_t>(k + 1)] - frqBins[static_cast<size_t>(k)], 1.0f);
    }

    for (int k = 0; k < numFreqBins; ++k) {
        float weights[NUM_CHROMA];
        float norm2 = 0.0f;
        for (int c = 0; c < NUM_CHROMA; ++c) {
            float d = frqBins[static_cast<size_t>(k)] - static_cast<float>(c);
            d = std::fmod(d + 6.0f + 10.0f * NUM_CHROMA, static_cast<float>(NUM_CHROMA)) - 6.0f;
            float ratio = 2.0f * d / binWidths[static_cast<size_t>(k)];
            float w = std::exp(-0.5f * ratio * ratio);
            weights[c] = w;
            norm2 += w * w;
        }

        float invNorm = (norm2 > 1e-20f) ? 1.0f / std::sqrt(norm2) : 0.0f;
        float octave = frqBins[static_cast<size_t>(k)] / NUM_CHROMA;
        float octArg = (octave - 5.0f) * 0.5f;
        float octaveWeight = std::exp(-0.5f * octArg * octArg);

        for (int c = 0; c < NUM_CHROMA; ++c) {
            int target = (c + NUM_CHROMA - 3) % NUM_CHROMA;
            float w = weights[c] * invNorm * octaveWeight;
            if (w > 1e-12f) {
                fb.rows[target].push_back({k, w});
            }
        }
    }
}

void ChromaExtractor::extractFrame(const Filterbank& fb, const float* spec, float* outChroma12) {
    float maxVal = 0.0f;
    for (int c = 0; c < NUM_CHROMA; ++c) {
        float sum = 0.0f;
        for (const auto& entry : fb.rows[c]) {
            sum += entry.weight * spec[entry.bin];
        }
        outChroma12[c] = sum;
        if (sum > maxVal) maxVal = sum;
    }

    // librosa.feature.chroma_stft defaults to infinity-norm normalization
    if (maxVal > 1e-10f) {
        float invMax = 1.0f / maxVal;
        for (int c = 0; c < NUM_CHROMA; ++c)
            outChroma12[c] *= invMax;
    }
}

void ChromaExtractor::extractFlat(const float* powerSpec, int numFreqBins, int numFrames,
                                  int sampleRate, int nFFT,
                                  std::vector<float>& chromagram) {
    numFreqBins_ = numFreqBins;
    numFrames_   = numFrames;
    chromagram.assign(static_cast<size_t>(numFrames) * NUM_CHROMA, 0.0f);
    if (!powerSpec || numFreqBins <= 0 || numFrames <= 0) return;

    Filterbank fb;
    buildFilterbank(numFreqBins, sampleRate, nFFT, fb);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < numFrames; ++t) {
        const float* spec = powerSpec + static_cast<size_t>(t) * numFreqBins;
        float* dst = chromagram.data() + static_cast<size_t>(t) * NUM_CHROMA;
        extractFrame(fb, spec, dst);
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
