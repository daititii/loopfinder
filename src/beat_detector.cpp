#include "loopfinder/beat_detector.h"
#include "loopfinder/stft.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
static inline int lfBeatOmpThreads() {
#ifdef __ANDROID__
    return std::max(1, std::min(4, omp_get_max_threads()));
#else
    return std::max(1, omp_get_max_threads());
#endif
}
#endif

namespace loopfinder {

bool BeatDetector::init(int hopSize, int sampleRate) {
    if (hopSize <= 0 || sampleRate <= 0) return false;
    hopSize_    = hopSize;
    sampleRate_ = sampleRate;
    return true;
}

bool BeatDetector::detectFromPowerSpec(const float* powerSpec, int numFreqBins, int numFrames,
                                       int sampleRate, int nFFT,
                                       std::vector<int>& beatFrames, float& bpm) const {
    beatFrames.clear();
    bpm = 120.0f;

    if (!powerSpec || numFreqBins <= 1 || numFrames < 8 || sampleRate <= 0 || hopSize_ <= 0) {
        return false;
    }

    // 1. Log-compressed spectral flux onset envelope (up to ~8000 Hz, matching librosa)
    //    log1p(cur) - log1p(prev) = log((1 + cur) / (1 + prev)), only evaluated when cur > prev.
    int maxBin = std::min(numFreqBins - 1,
                          std::max(2, static_cast<int>(8000.0f * nFFT / sampleRate)));

    std::vector<float> flux(static_cast<size_t>(numFrames), 0.0f);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(lfBeatOmpThreads())
#endif
    for (int t = 1; t < numFrames; ++t) {
        const float* prev = powerSpec + static_cast<size_t>(t - 1) * numFreqBins;
        const float* cur  = powerSpec + static_cast<size_t>(t) * numFreqBins;
        float sum = 0.0f;
        for (int k = 1; k <= maxBin; ++k) {
            float c = cur[k];
            float p = prev[k];
            if (c > p) {
                sum += std::log((1.0f + c) / (1.0f + p));
            }
        }
        flux[static_cast<size_t>(t)] = sum;
    }

    return detectFromFlux(flux, sampleRate, beatFrames, bpm);
}

bool BeatDetector::detectFromFlux(const std::vector<float>& flux, int sampleRate,
                                  std::vector<int>& beatFrames, float& bpm) const {
    beatFrames.clear();
    bpm = 120.0f;

    const int numFrames = static_cast<int>(flux.size());
    if (numFrames < 8 || sampleRate <= 0 || hopSize_ <= 0) {
        return false;
    }

    // Local mean subtraction & half-wave rectification (prefix sums for O(N))
    std::vector<double> csum(static_cast<size_t>(numFrames) + 1, 0.0);
    std::vector<double> csum2(static_cast<size_t>(numFrames) + 1, 0.0);
    for (int t = 0; t < numFrames; ++t) {
        double v = flux[static_cast<size_t>(t)];
        csum[static_cast<size_t>(t) + 1]  = csum[static_cast<size_t>(t)] + v;
        csum2[static_cast<size_t>(t) + 1] = csum2[static_cast<size_t>(t)] + v * v;
    }

    const int meanRadius = std::max(4, static_cast<int>(0.25f * sampleRate / hopSize_));
    std::vector<float> onsetEnv(static_cast<size_t>(numFrames), 0.0f);
    double envSumSq = 0.0;

    for (int t = 0; t < numFrames; ++t) {
        int lo = std::max(0, t - meanRadius);
        int hi = std::min(numFrames, t + meanRadius + 1);
        double localMean = (csum[static_cast<size_t>(hi)] - csum[static_cast<size_t>(lo)]) /
                           static_cast<double>(hi - lo);
        float val = std::max(0.0f, flux[static_cast<size_t>(t)] - static_cast<float>(localMean));
        onsetEnv[static_cast<size_t>(t)] = val;
        envSumSq += static_cast<double>(val) * val;
    }

    float rms = static_cast<float>(std::sqrt(envSumSq / static_cast<double>(numFrames)));
    if (rms <= 1e-8f) {
        return true;
    }
    const float invRms = 1.0f / rms;
    for (float& v : onsetEnv) v *= invRms;

    // 2. Autocorrelation tempogram with log-normal prior centered at 120 BPM
    const float fps = static_cast<float>(sampleRate) / static_cast<float>(hopSize_);
    int minLag = std::max(2, static_cast<int>(std::floor(60.0f * fps / 220.0f)));
    int maxLag = std::min(numFrames / 2, static_cast<int>(std::ceil(60.0f * fps / 50.0f)));

    int bestLag = std::max(minLag, static_cast<int>(std::round(60.0f * fps / 120.0f)));
    double bestScore = -1.0;

    // Evaluate autocorrelation over up to ~90s of audio (or full track if shorter) for speed
    const int acfFrames = std::min(numFrames, static_cast<int>(90.0f * fps));
    const int acfOffset = (numFrames - acfFrames) / 2;

    if (maxLag > minLag && acfFrames > maxLag + 4) {
        int numLags = maxLag - minLag + 1;
        std::vector<double> lagScores(static_cast<size_t>(numLags), -1.0);
        const float* base = onsetEnv.data() + acfOffset;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(lfBeatOmpThreads())
#endif
        for (int idx = 0; idx < numLags; ++idx) {
            int lag = minLag + idx;
            double corr = 0.0;
            int count = acfFrames - lag;
            const float* b = base + lag;
            for (int i = 0; i < count; ++i) {
                corr += static_cast<double>(base[i]) * b[i];
            }
            corr /= static_cast<double>(count);

            float candBpm = 60.0f * fps / static_cast<float>(lag);
            double logRatio = std::log2(static_cast<double>(candBpm) / 120.0);
            double prior = std::exp(-0.5 * logRatio * logRatio);
            lagScores[static_cast<size_t>(idx)] = corr * prior;
        }

        for (int idx = 0; idx < numLags; ++idx) {
            if (lagScores[static_cast<size_t>(idx)] > bestScore) {
                bestScore = lagScores[static_cast<size_t>(idx)];
                bestLag = minLag + idx;
            }
        }
    }

    bpm = 60.0f * fps / static_cast<float>(std::max(1, bestLag));
    if (bpm < 50.0f || bpm > 220.0f) bpm = 120.0f;

    // 3. Ellis (2007) dynamic programming beat tracking (same core algorithm as librosa.beat.beat_track)
    const float period = std::max(2.0f, 60.0f * fps / bpm);

    // Gaussian-smoothed local beat score around onset envelope
    const int smoothRad = std::max(1, static_cast<int>(std::round(period / 8.0f)));
    const float sigma = std::max(1.0f, period / 32.0f);
    std::vector<float> kernel(static_cast<size_t>(2 * smoothRad + 1));
    for (int d = -smoothRad; d <= smoothRad; ++d) {
        float x = static_cast<float>(d) / sigma;
        kernel[static_cast<size_t>(d + smoothRad)] = std::exp(-0.5f * x * x);
    }

    std::vector<float> localScore(static_cast<size_t>(numFrames), 0.0f);
    for (int t = 0; t < numFrames; ++t) {
        float acc = 0.0f;
        int dLo = std::max(-smoothRad, -t);
        int dHi = std::min(smoothRad, numFrames - 1 - t);
        for (int d = dLo; d <= dHi; ++d) {
            acc += onsetEnv[static_cast<size_t>(t + d)] * kernel[static_cast<size_t>(d + smoothRad)];
        }
        localScore[static_cast<size_t>(t)] = acc;
    }

    const int minStep = std::max(1, static_cast<int>(std::round(0.5f * period)));
    const int maxStep = std::min(numFrames - 1, static_cast<int>(std::round(2.0f * period)));
    constexpr float kTightness = 100.0f;

    std::vector<float> penaltyLut(static_cast<size_t>(maxStep + 1), 0.0f);
    for (int step = minStep; step <= maxStep; ++step) {
        float logDev = std::log(static_cast<float>(step) / period);
        penaltyLut[static_cast<size_t>(step)] = kTightness * logDev * logDev;
    }

    std::vector<float> cumScore(static_cast<size_t>(numFrames), 0.0f);
    std::vector<int>   backlink(static_cast<size_t>(numFrames), -1);

    for (int t = 0; t < numFrames; ++t) {
        float bestPrev = 0.0f;
        int   bestIdx  = -1;
        int   stepHi   = std::min(t, maxStep);
        for (int step = minStep; step <= stepHi; ++step) {
            int prev = t - step;
            float s = cumScore[static_cast<size_t>(prev)] - penaltyLut[static_cast<size_t>(step)];
            if (s > bestPrev) {
                bestPrev = s;
                bestIdx  = prev;
            }
        }
        cumScore[static_cast<size_t>(t)] = localScore[static_cast<size_t>(t)] + bestPrev;
        backlink[static_cast<size_t>(t)] = bestIdx;
    }

    // Backtrack from best ending beat near the tail
    int tailStart = std::max(0, numFrames - maxStep);
    int cur = tailStart;
    float maxTail = -1e30f;
    for (int t = tailStart; t < numFrames; ++t) {
        if (cumScore[static_cast<size_t>(t)] > maxTail) {
            maxTail = cumScore[static_cast<size_t>(t)];
            cur = t;
        }
    }

    std::vector<int> dpBeats;
    dpBeats.reserve(static_cast<size_t>(numFrames / std::max(1.0f, period)) + 8);
    while (cur >= 0) {
        dpBeats.push_back(cur);
        cur = backlink[static_cast<size_t>(cur)];
    }
    std::reverse(dpBeats.begin(), dpBeats.end());
    beatFrames.insert(beatFrames.end(), dpBeats.begin(), dpBeats.end());

    // 4. Also include strong local onset peaks (PLP-like transient coverage)
    const int minOnsetGap = std::max(4, static_cast<int>(0.08f * fps));
    constexpr int kOnsetRadius = 20;
    int lastPicked = -minOnsetGap;
    for (int t = 2; t < numFrames - 2; ++t) {
        float v = flux[static_cast<size_t>(t)];
        if (v < flux[static_cast<size_t>(t - 1)] || v <= flux[static_cast<size_t>(t + 1)])
            continue;
        if (v < flux[static_cast<size_t>(t - 2)] || v < flux[static_cast<size_t>(t + 2)])
            continue;

        int lo = std::max(0, t - kOnsetRadius);
        int hi = std::min(numFrames, t + kOnsetRadius + 1);
        double cnt = static_cast<double>(hi - lo);
        double mean = (csum[static_cast<size_t>(hi)] - csum[static_cast<size_t>(lo)]) / cnt;
        double var  = (csum2[static_cast<size_t>(hi)] - csum2[static_cast<size_t>(lo)]) / cnt - mean * mean;
        double stdDev = std::sqrt(std::max(0.0, var));

        if (v > static_cast<float>(mean + 0.6 * stdDev) && (t - lastPicked) >= minOnsetGap) {
            beatFrames.push_back(t);
            lastPicked = t;
        }
    }

    std::sort(beatFrames.begin(), beatFrames.end());
    beatFrames.erase(std::unique(beatFrames.begin(), beatFrames.end()), beatFrames.end());
    return true;
}

bool BeatDetector::detect(const float* monoSignal, int signalLen,
                          std::vector<int>& beatFrames, float& bpm) const {
    if (!monoSignal || signalLen <= 0 || sampleRate_ <= 0 || hopSize_ <= 0) return false;
    STFT stft;
    constexpr int kDefaultFFT = 2048;
    if (!stft.init(kDefaultFFT, hopSize_)) return false;

    std::vector<float> powerFlat;
    int numFreqBins = 0, numFrames = 0;
    stft.computePowerFlat(monoSignal, signalLen, powerFlat, numFreqBins, numFrames);
    return detectFromPowerSpec(powerFlat.data(), numFreqBins, numFrames,
                               sampleRate_, kDefaultFFT, beatFrames, bpm);
}

} // namespace loopfinder
