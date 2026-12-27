#include "loopfinder/loop_finder.h"
#include "loopfinder/audio_decoder.h"
#include "loopfinder/beat_detector.h"
#include "loopfinder/chroma.h"
#include "loopfinder/hpss.h"
#include "loopfinder/stft.h"
#include "pffft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
static inline int lfOmpThreads() {
#ifdef __ANDROID__
    return std::max(1, std::min(4, omp_get_max_threads()));
#else
    return std::max(1, omp_get_max_threads());
#endif
}
#endif

#ifdef LOOPFINDER_DEBUG
#define LF_LOG(fmt, ...) fprintf(stderr, fmt "\n", ##__VA_ARGS__)
#define LF_PERF(step, ms) \
    fprintf(stderr, "[loopfinder] %s: %lld ms\n", step, (long long)(ms))
#else
#define LF_LOG(fmt, ...) ((void)0)
#define LF_PERF(step, ms) ((void)0)
#endif

namespace loopfinder {

namespace {

// Perceptual scoring & anti-crackle constants
constexpr float kBoundaryLoudnessWindowSec   = 0.20f;
constexpr float kBoundaryLoudnessPenaltyCap  = 0.08f;
constexpr float kBoundaryLoudnessRefDb       = 3.5f;

constexpr float kMacroLoudnessWindowSec      = 1.0f;
constexpr float kMacroLoudnessPenaltyCap     = 0.12f;
constexpr float kMacroLoudnessRefDb          = 5.0f;

constexpr float kBidirectionalBlendWeight    = 0.03f;

constexpr float kCracklePenaltyCap           = 0.05f;
constexpr float kCrackleRefExcess            = 0.15f;
constexpr int   kCrackleContextSamples       = 64;

constexpr float kDedupProximitySec           = 0.05f;

int nextPow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// Compute mean A-weighted loudness (dB) over [start, end) using O(1) prefix sum.
bool windowMeanDb(const std::vector<double>& csum, int start, int end, float& outDb) {
    int n = static_cast<int>(csum.size()) - 1;
    start = std::max(0, std::min(n, start));
    end   = std::max(start, std::min(n, end));
    if (end <= start) return false;
    double meanEnergy = (csum[static_cast<size_t>(end)] - csum[static_cast<size_t>(start)])
                        / static_cast<double>(end - start);
    outDb = static_cast<float>(10.0 * std::log10(std::max(meanEnergy, 1e-20)));
    return true;
}

float boundaryLoudnessDiffDb(int b1, int b2, const std::vector<double>& csum,
                             int windowFrames, bool useLookahead, float fallbackDb) {
    int n = static_cast<int>(csum.size()) - 1;
    int minAvail = std::max(1, windowFrames / 2);

    bool hasPost = false;
    float dPost = 0.0f;
    if ((n - b2) >= minAvail && (n - b1) >= minAvail) {
        float l1 = 0.0f, l2 = 0.0f;
        if (windowMeanDb(csum, b1, b1 + windowFrames, l1) &&
            windowMeanDb(csum, b2, b2 + windowFrames, l2)) {
            dPost = std::abs(l1 - l2);
            hasPost = true;
        }
    }

    bool hasPre = false;
    float dPre = 0.0f;
    if (b1 >= minAvail && b2 >= minAvail) {
        float l1 = 0.0f, l2 = 0.0f;
        if (windowMeanDb(csum, b1 - windowFrames, b1, l1) &&
            windowMeanDb(csum, b2 - windowFrames, b2, l2)) {
            dPre = std::abs(l1 - l2);
            hasPre = true;
        }
    }

    if (useLookahead) {
        if (hasPost) return dPost;
        if (hasPre)  return dPre;
    } else {
        if (hasPre)  return dPre;
        if (hasPost) return dPost;
    }
    return fallbackDb;
}

float quadraticBoundedPenalty(float val, float maxPenalty, float refVal) {
    float ratio = std::min(1.0f, std::max(0.0f, val) / refVal);
    return maxPenalty * ratio * ratio;
}

// Macroscopic (~1 s) across-boundary loudness cliff at b2 -> b1.
// Takes min(|L(b2-W..b2) - L(b1..b1+W)|, |L(b2..b2+W) - L(b1..b1+W)|)
// so fade-outs and synchronized drops are not penalized, while loud-body -> quiet-intro cliffs are.
float macroLoudnessCliffDb(int b1, int b2, const std::vector<double>& csum, int windowFrames) {
    int n = static_cast<int>(csum.size()) - 1;
    int minAvail = std::max(1, windowFrames / 2);
    if ((n - b1) < minAvail || b2 < minAvail) return 0.0f;

    float lStartPost = 0.0f, lEndPre = 0.0f;
    if (!windowMeanDb(csum, b1, b1 + windowFrames, lStartPost) ||
        !windowMeanDb(csum, b2 - windowFrames, b2, lEndPre)) {
        return 0.0f;
    }

    float dCross = std::abs(lEndPre - lStartPost);
    if ((n - b2) >= minAvail) {
        float lEndPost = 0.0f;
        if (windowMeanDb(csum, b2, b2 + windowFrames, lEndPost)) {
            return std::min(dCross, std::abs(lEndPost - lStartPost));
        }
    }
    return dCross;
}

// ---- Multi-channel sample-level transition refinement & crackle detection ----

float transitionDiscontinuityCost(const float* audio, int channels, int64_t s, int64_t e) {
    float worst = 0.0f;
    const float* fm2  = audio + (e - 2) * channels;
    const float* fm1  = audio + (e - 1) * channels;
    const float* fe   = audio + e * channels;
    const float* fsm1 = audio + (s - 1) * channels;
    const float* f0   = audio + s * channels;
    const float* fp1  = audio + (s + 1) * channels;

    for (int c = 0; c < channels; ++c) {
        float d2L  = std::abs(f0[c] - 2.0f * fm1[c] + fm2[c]);
        float d2R  = std::abs(fp1[c] - 2.0f * f0[c] + fm1[c]);
        float d2   = std::max(d2L, d2R);
        float cont = 0.5f * (std::abs(f0[c] - fe[c]) + std::abs(fsm1[c] - fm1[c]));
        float val  = d2 + cont;
        if (val > worst) worst = val;
    }
    return worst;
}

void refinePairJoint(const float* audio, int64_t nFrames, int channels,
                     int64_t sInit, int64_t eInit,
                     int64_t sAnchor, int64_t eAnchor,
                     int radius, int maxRelDrift,
                     int64_t& outS, int64_t& outE) {
    int64_t bestS = sInit;
    int64_t bestE = eInit;
    float bestCost = 1e9f;

    if (bestE >= 2 && bestS >= 1 && bestS + 1 < nFrames && bestE < nFrames) {
        bestCost = transitionDiscontinuityCost(audio, channels, bestS, bestE);
    }

    // 1. Equal-duration joint sweep preserving exact loop period
    int64_t kLo = std::max<int64_t>({-radius, 1 - sInit, 2 - eInit});
    int64_t kHi = std::min<int64_t>({radius, (nFrames - 2) - sInit, (nFrames - 1) - eInit});
    float denomR = static_cast<float>(std::max(1, radius));

    for (int64_t k = kLo; k <= kHi; ++k) {
        int64_t s = sInit + k;
        int64_t e = eInit + k;
        if (e <= s) continue;
        float cost = transitionDiscontinuityCost(audio, channels, s, e);
        cost += 1e-4f * static_cast<float>(std::abs(s - sAnchor) + std::abs(e - eAnchor)) / denomR;
        if (cost < bestCost) {
            bestCost = cost;
            bestS = s;
            bestE = e;
        }
    }

    // 2. If noticeable discontinuity remains, allow bounded relative adjustment
    if (bestCost > 0.01f) {
        int64_t sLo = std::max<int64_t>(1, sInit - radius);
        int64_t sHi = std::min<int64_t>(nFrames - 2, sInit + radius);
        int64_t eLoGlobal = std::max<int64_t>(2, eInit - radius);
        int64_t eHiGlobal = std::min<int64_t>(nFrames - 1, eInit + radius);
        int64_t baseDur = eInit - sInit;
        float denomD = static_cast<float>(std::max(1, maxRelDrift));

        int64_t coarseS = bestS;
        int64_t coarseE = bestE;
        float coarseCost = bestCost;

        for (int64_t s = sLo; s <= sHi; s += 4) {
            int64_t eLo = std::max({eLoGlobal, s + baseDur - maxRelDrift, s + 1});
            int64_t eHi = std::min(eHiGlobal, s + baseDur + maxRelDrift);
            for (int64_t e = eLo; e <= eHi; e += 4) {
                float cost = transitionDiscontinuityCost(audio, channels, s, e);
                cost += 2e-3f * static_cast<float>(std::abs((e - s) - baseDur)) / denomD;
                if (cost < coarseCost) {
                    coarseCost = cost;
                    coarseS = s;
                    coarseE = e;
                }
            }
        }

        int64_t fsLo = std::max(sLo, coarseS - 4);
        int64_t fsHi = std::min(sHi, coarseS + 4);
        int64_t feLo = std::max(eLoGlobal, coarseE - 4);
        int64_t feHi = std::min(eHiGlobal, coarseE + 4);
        for (int64_t s = fsLo; s <= fsHi; ++s) {
            for (int64_t e = feLo; e <= feHi; ++e) {
                if (e <= s || std::abs((e - s) - baseDur) > maxRelDrift) continue;
                float cost = transitionDiscontinuityCost(audio, channels, s, e);
                cost += 2e-3f * static_cast<float>(std::abs((e - s) - baseDur)) / denomD;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestS = s;
                    bestE = e;
                }
            }
        }
    }

    outS = bestS;
    outE = bestE;
}

struct RefineScratch {
    int cachedNFFT = 0;
    pffft::PFFFT_Setup* setup = nullptr;
    float* tpl   = nullptr;
    float* src   = nullptr;
    float* fSrc  = nullptr;
    float* fTpl  = nullptr;
    float* fProd = nullptr;
    float* cc    = nullptr;
    float* work  = nullptr;
    std::vector<double> srcSq;

    void release() {
        if (setup) { pffft::pffft_destroy_setup(setup); setup = nullptr; }
        if (tpl)   { pffft::pffft_aligned_free(tpl);   tpl   = nullptr; }
        if (src)   { pffft::pffft_aligned_free(src);   src   = nullptr; }
        if (fSrc)  { pffft::pffft_aligned_free(fSrc);  fSrc  = nullptr; }
        if (fTpl)  { pffft::pffft_aligned_free(fTpl);  fTpl  = nullptr; }
        if (fProd) { pffft::pffft_aligned_free(fProd); fProd = nullptr; }
        if (cc)    { pffft::pffft_aligned_free(cc);    cc    = nullptr; }
        if (work)  { pffft::pffft_aligned_free(work);  work  = nullptr; }
        cachedNFFT = 0;
    }

    ~RefineScratch() { release(); }

    bool ensureFFT(int nFFT) {
        if (cachedNFFT == nFFT && setup) return true;
        release();
        if (nFFT < 32 || (nFFT % 32) != 0) return false;
        setup = pffft::pffft_new_setup(nFFT, pffft::PFFFT_REAL);
        if (!setup) return false;
        const size_t bytes = static_cast<size_t>(nFFT) * sizeof(float);
        tpl   = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        src   = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        fSrc  = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        fTpl  = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        fProd = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        cc    = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        work  = static_cast<float*>(pffft::pffft_aligned_malloc(bytes));
        if (!tpl || !src || !fSrc || !fTpl || !fProd || !cc || !work) {
            release();
            return false;
        }
        cachedNFFT = nFFT;
        return true;
    }
};

void refineLoopTransition(const float* audio, int64_t nFrames, int channels,
                          int sampleRate, int64_t startSample, int64_t endSample,
                          RefineScratch& scratch,
                          int64_t& outStart, int64_t& outEnd) {
    if (!audio || nFrames < 4 || channels <= 0) {
        outStart = std::max<int64_t>(0, std::min(startSample, std::max<int64_t>(0, nFrames - 1)));
        outEnd   = std::max<int64_t>(0, std::min(endSample, std::max<int64_t>(0, nFrames - 1)));
        return;
    }

    int64_t s0 = std::min(std::max<int64_t>(1, startSample), nFrames - 2);
    int64_t e0 = std::min(std::max<int64_t>(2, endSample), nFrames - 1);
    if (e0 <= s0) {
        outStart = s0;
        outEnd   = e0;
        return;
    }

    // Stage 1: sub-frame waveform phase alignment via FFT cross-correlation (+/- 1 STFT hop)
    int maxLag = std::min(512, std::max(1, sampleRate / 80));
    int64_t halfWin64 = std::min<int64_t>({
        512, s0, nFrames - s0, e0 - maxLag, nFrames - e0 - maxLag
    });
    int64_t eAligned = e0;

    if (halfWin64 >= 128) {
        int halfWin = static_cast<int>(halfWin64);
        int tplLen  = 2 * halfWin;
        int srcLen  = 2 * (halfWin + maxLag);
        int nFFT    = std::max(32, nextPow2(srcLen + tplLen - 1));
        int halfFFT = nFFT / 2;

        if (scratch.ensureFFT(nFFT)) {
            std::memset(scratch.tpl, 0, static_cast<size_t>(nFFT) * sizeof(float));
            std::memset(scratch.src, 0, static_cast<size_t>(nFFT) * sizeof(float));

            const float invCh = 1.0f / static_cast<float>(channels);
            double tplMean = 0.0;
            for (int i = 0; i < tplLen; ++i) {
                const float* f = audio + (s0 - halfWin + i) * channels;
                float sum = 0.0f;
                for (int c = 0; c < channels; ++c) sum += f[c];
                float v = sum * invCh;
                scratch.tpl[i] = v;
                tplMean += v;
            }
            tplMean /= tplLen;

            double tplNormSq = 0.0;
            for (int i = 0; i < tplLen; ++i) {
                scratch.tpl[i] -= static_cast<float>(tplMean);
                double v = scratch.tpl[i];
                tplNormSq += v * v;
            }
            double tplNorm = std::sqrt(tplNormSq);

            if (tplNorm > 1e-6) {
                scratch.srcSq.assign(static_cast<size_t>(srcLen) + 1, 0.0);
                for (int i = 0; i < srcLen; ++i) {
                    const float* f = audio + (e0 - halfWin - maxLag + i) * channels;
                    float sum = 0.0f;
                    for (int c = 0; c < channels; ++c) sum += f[c];
                    float v = sum * invCh;
                    scratch.src[i] = v;
                    scratch.srcSq[static_cast<size_t>(i) + 1] =
                        scratch.srcSq[static_cast<size_t>(i)] + static_cast<double>(v) * v;
                }

                pffft::pffft_transform_ordered(scratch.setup, scratch.src, scratch.fSrc, scratch.work, pffft::PFFFT_FORWARD);
                pffft::pffft_transform_ordered(scratch.setup, scratch.tpl, scratch.fTpl, scratch.work, pffft::PFFFT_FORWARD);

                // fSrc * conj(fTpl) in PFFFT ordered real format:
                // [0] = DC, [1] = Nyquist, [2k, 2k+1] = Re(k), Im(k)
                scratch.fProd[0] = scratch.fSrc[0] * scratch.fTpl[0];
                scratch.fProd[1] = scratch.fSrc[1] * scratch.fTpl[1];
                for (int k = 1; k < halfFFT; ++k) {
                    float ar = scratch.fSrc[2 * k];
                    float ai = scratch.fSrc[2 * k + 1];
                    float br = scratch.fTpl[2 * k];
                    float bi = scratch.fTpl[2 * k + 1];
                    scratch.fProd[2 * k]     = ar * br + ai * bi;
                    scratch.fProd[2 * k + 1] = ai * br - ar * bi;
                }
                pffft::pffft_transform_ordered(scratch.setup, scratch.fProd, scratch.cc, scratch.work, pffft::PFFFT_BACKWARD);

                int numLags = 2 * maxLag + 1;
                double invNFFT = 1.0 / static_cast<double>(nFFT);
                int bestIdx = maxLag;
                double bestCorr = -2.0;

                for (int idx = 0; idx < numLags; ++idx) {
                    double energy = std::max(
                        scratch.srcSq[static_cast<size_t>(tplLen + idx)] - scratch.srcSq[static_cast<size_t>(idx)],
                        1e-12);
                    double corr = (static_cast<double>(scratch.cc[idx]) * invNFFT)
                                  / (tplNorm * std::sqrt(energy));
                    if (corr > bestCorr) {
                        bestCorr = corr;
                        bestIdx = idx;
                    }
                }

                if (bestCorr >= 0.5) {
                    int lag = bestIdx - maxLag;
                    if (e0 + lag > s0) eAligned = e0 + lag;
                }
            }
        }
    }

    // Stage 2: joint multi-channel minimum-crackle transition search (+/- 5 ms, +/- 3 ms max relative drift)
    int radius = std::max(1, sampleRate / 200);
    int maxRelDrift = std::max(1, (3 * sampleRate) / 1000);
    refinePairJoint(audio, nFrames, channels, s0, eAligned, s0, e0, radius, maxRelDrift,
                    outStart, outEnd);
}

// Measures peak-normalized excess 2nd-order finite-difference impulse at the transition
// above the local 95th-percentile natural curvature across all channels.
float transitionCrackleExcess(const float* audio, int64_t nFrames, int channels,
                              float peak, int64_t loopStart, int64_t loopEnd) {
    if (!audio || channels <= 0 || peak <= 1e-8f ||
        loopEnd < 2 || loopStart < 1 || loopStart + 1 >= nFrames || loopEnd >= nFrames) {
        return 0.0f;
    }

    const float invPeak = 1.0f / peak;
    const int64_t e0 = std::max<int64_t>(0, loopEnd - kCrackleContextSamples);
    const int64_t s1 = std::min<int64_t>(nFrames, loopStart + kCrackleContextSamples);

    float maxExcess = 0.0f;
    std::vector<float> natVals;
    natVals.reserve(static_cast<size_t>(kCrackleContextSamples) * 2);

    for (int c = 0; c < channels; ++c) {
        float ym2  = audio[(loopEnd - 2) * channels + c];
        float ym1  = audio[(loopEnd - 1) * channels + c];
        float y0   = audio[loopStart * channels + c];
        float yp1  = audio[(loopStart + 1) * channels + c];
        float d2L  = std::abs(y0 - 2.0f * ym1 + ym2) * invPeak;
        float d2R  = std::abs(yp1 - 2.0f * y0 + ym1) * invPeak;
        float d2Tr = std::max(d2L, d2R);

        natVals.clear();
        for (int64_t i = e0; i + 2 < loopEnd; ++i) {
            float a = audio[i * channels + c];
            float b = audio[(i + 1) * channels + c];
            float d = audio[(i + 2) * channels + c];
            natVals.push_back(std::abs(d - 2.0f * b + a) * invPeak);
        }
        for (int64_t i = loopStart; i + 2 < s1; ++i) {
            float a = audio[i * channels + c];
            float b = audio[(i + 1) * channels + c];
            float d = audio[(i + 2) * channels + c];
            natVals.push_back(std::abs(d - 2.0f * b + a) * invPeak);
        }

        float natP95 = 0.0f;
        if (!natVals.empty()) {
            size_t idx95 = std::min(natVals.size() - 1,
                                    static_cast<size_t>(0.95 * static_cast<double>(natVals.size() - 1)));
            std::nth_element(natVals.begin(), natVals.begin() + idx95, natVals.end());
            natP95 = natVals[idx95];
        }
        float excess = d2Tr - natP95;
        if (excess > maxExcess) maxExcess = excess;
    }
    return maxExcess;
}

// O(N) 2D spatial grid deduplication on score-sorted candidates.
void deduplicateSamplePairs(std::vector<LoopPoint>& pairs, int64_t toleranceSamples) {
    if (pairs.size() <= 1) return;
    if (toleranceSamples <= 0) toleranceSamples = 1;

    struct CellKey {
        int64_t bx;
        int64_t by;
        bool operator==(const CellKey& o) const { return bx == o.bx && by == o.by; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const {
            size_t h1 = std::hash<int64_t>{}(k.bx);
            size_t h2 = std::hash<int64_t>{}(k.by);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    std::unordered_map<CellKey, std::vector<std::pair<int64_t, int64_t>>, CellHash> grid;
    std::vector<LoopPoint> kept;
    kept.reserve(pairs.size());

    for (const auto& lp : pairs) {
        int64_t bx = lp.loopStart / toleranceSamples;
        int64_t by = lp.loopEnd / toleranceSamples;
        bool isDup = false;
        for (int64_t dx = -1; dx <= 1 && !isDup; ++dx) {
            for (int64_t dy = -1; dy <= 1 && !isDup; ++dy) {
                auto it = grid.find({bx + dx, by + dy});
                if (it == grid.end()) continue;
                for (const auto& p : it->second) {
                    if (std::abs(lp.loopStart - p.first) <= toleranceSamples &&
                        std::abs(lp.loopEnd - p.second) <= toleranceSamples) {
                        isDup = true;
                        break;
                    }
                }
            }
        }
        if (!isDup) {
            grid[{bx, by}].push_back({lp.loopStart, lp.loopEnd});
            kept.push_back(lp);
        }
    }
    pairs = std::move(kept);
}

} // namespace

// ---- Utility functions ----

float LoopFinder::dotProduct12(const float* a, const float* b) {
    float dot = 0.0f;
    for (int i = 0; i < 12; ++i) dot += a[i] * b[i];
    return std::max(0.0f, dot);
}

float LoopFinder::vectorNorm12(const float* v) {
    float sum = 0.0f;
    for (int i = 0; i < 12; ++i) sum += v[i] * v[i];
    return std::sqrt(sum);
}

void LoopFinder::geometricWeights(int len, float* weights, float start, float stop) {
    if (len <= 0) return;
    if (len == 1) { weights[0] = start; return; }
    float ratio = std::pow(stop / start, 1.0f / static_cast<float>(len - 1));
    weights[0] = start;
    for (int i = 1; i < len; ++i)
        weights[i] = weights[i - 1] * ratio;
}

// ---- Candidate pair enumeration ----

void LoopFinder::findCandidatePairs(const std::vector<float>& chromaFlat, int numFrames,
                                    const std::vector<float>& framePeakDb,
                                    const std::vector<int>& beats,
                                    int minLoopFrames, int maxLoopFrames,
                                    float noteDevThreshold, float maxLoudnessDiffDb,
                                    std::vector<LoopPoint>& candidates) {
    candidates.clear();
    if (beats.size() < 2 || numFrames <= 0) return;

    const int numBeats = static_cast<int>(beats.size());
    std::vector<float> beatChroma(static_cast<size_t>(numBeats) * 12, 0.0f);
    std::vector<float> beatPeakDb(static_cast<size_t>(numBeats), 0.0f);
    std::vector<float> beatNoteThreshSq(static_cast<size_t>(numBeats), 0.0f);

    for (int i = 0; i < numBeats; ++i) {
        int f = beats[static_cast<size_t>(i)];
        if (f < 0 || f >= numFrames) continue;
        const float* src = chromaFlat.data() + static_cast<size_t>(f) * 12;
        float* dst = beatChroma.data() + static_cast<size_t>(i) * 12;
        for (int c = 0; c < 12; ++c) dst[c] = src[c];
        beatPeakDb[static_cast<size_t>(i)] = framePeakDb[static_cast<size_t>(f)];
        float th = vectorNorm12(dst) * noteDevThreshold;
        beatNoteThreshSq[static_cast<size_t>(i)] = th * th;
    }

#ifdef _OPENMP
    const int numThreads = lfOmpThreads();
    std::vector<std::vector<LoopPoint>> threadCands(static_cast<size_t>(numThreads));
    #pragma omp parallel num_threads(numThreads)
    {
        auto& local = threadCands[static_cast<size_t>(omp_get_thread_num())];
        #pragma omp for schedule(dynamic, 32)
        for (int endIdx = 0; endIdx < numBeats; ++endIdx) {
            int loopEnd = beats[static_cast<size_t>(endIdx)];
            if (loopEnd < 0 || loopEnd >= numFrames) continue;
            const float loudEnd = beatPeakDb[static_cast<size_t>(endIdx)];
            const float* chromaEnd = beatChroma.data() + static_cast<size_t>(endIdx) * 12;
            const float noteThreshSq = beatNoteThreshSq[static_cast<size_t>(endIdx)];

            int maxValidStart = loopEnd - minLoopFrames;
            auto it = std::upper_bound(beats.begin(), beats.begin() + endIdx, maxValidStart);
            int startHi = static_cast<int>(it - beats.begin()) - 1;

            for (int startIdx = startHi; startIdx >= 0; --startIdx) {
                int loopStart = beats[static_cast<size_t>(startIdx)];
                if (loopStart < 0 || loopStart >= numFrames) continue;
                int loopLen = loopEnd - loopStart;
                if (loopLen > maxLoopFrames) break;

                float loudDiff = std::abs(loudEnd - beatPeakDb[static_cast<size_t>(startIdx)]);
                if (loudDiff > maxLoudnessDiffDb) continue;

                const float* chromaStart = beatChroma.data() + static_cast<size_t>(startIdx) * 12;
                float distSq = 0.0f;
                for (int c = 0; c < 12; ++c) {
                    float d = chromaEnd[c] - chromaStart[c];
                    distSq += d * d;
                }
                if (distSq > noteThreshSq) continue;

                LoopPoint lp;
                lp.loopStart      = loopStart;
                lp.loopEnd        = loopEnd;
                lp.loopStartFrame = loopStart;
                lp.loopEndFrame   = loopEnd;
                lp.noteDiff       = std::sqrt(distSq);
                lp.loudnessDiff   = loudDiff;
                lp.score          = 0.0f;
                local.push_back(lp);
            }
        }
    }
    size_t totalFound = 0;
    for (const auto& v : threadCands) totalFound += v.size();
    candidates.reserve(totalFound);
    for (auto& v : threadCands) {
        candidates.insert(candidates.end(), v.begin(), v.end());
    }
#else
    for (int endIdx = 0; endIdx < numBeats; ++endIdx) {
        int loopEnd = beats[static_cast<size_t>(endIdx)];
        if (loopEnd < 0 || loopEnd >= numFrames) continue;
        const float loudEnd = beatPeakDb[static_cast<size_t>(endIdx)];
        const float* chromaEnd = beatChroma.data() + static_cast<size_t>(endIdx) * 12;
        const float noteThreshSq = beatNoteThreshSq[static_cast<size_t>(endIdx)];

        int maxValidStart = loopEnd - minLoopFrames;
        auto it = std::upper_bound(beats.begin(), beats.begin() + endIdx, maxValidStart);
        int startHi = static_cast<int>(it - beats.begin()) - 1;

        for (int startIdx = startHi; startIdx >= 0; --startIdx) {
            int loopStart = beats[static_cast<size_t>(startIdx)];
            if (loopStart < 0 || loopStart >= numFrames) continue;
            int loopLen = loopEnd - loopStart;
            if (loopLen > maxLoopFrames) break;

            float loudDiff = std::abs(loudEnd - beatPeakDb[static_cast<size_t>(startIdx)]);
            if (loudDiff > maxLoudnessDiffDb) continue;

            const float* chromaStart = beatChroma.data() + static_cast<size_t>(startIdx) * 12;
            float distSq = 0.0f;
            for (int c = 0; c < 12; ++c) {
                float d = chromaEnd[c] - chromaStart[c];
                distSq += d * d;
            }
            if (distSq > noteThreshSq) continue;

            LoopPoint lp;
            lp.loopStart      = loopStart;
            lp.loopEnd        = loopEnd;
            lp.loopStartFrame = loopStart;
            lp.loopEndFrame   = loopEnd;
            lp.noteDiff       = std::sqrt(distSq);
            lp.loudnessDiff   = loudDiff;
            lp.score          = 0.0f;
            candidates.push_back(lp);
        }
    }
#endif
    LF_LOG("[findCandidatePairs] beats=%d found=%zu", numBeats, candidates.size());
}

// ---- Perceptual bidirectional scoring ----

void LoopFinder::scoreCandidates(const std::vector<float>& chromaFlat, int numFrames,
                                 const std::vector<double>& loudnessCsum,
                                 float bpm, int hopSize, int sampleRate,
                                 std::vector<LoopPoint>& candidates) {
    if (candidates.empty() || numFrames <= 0) return;

    // Pre-normalize chroma frames to L2 unit length for fast cosine similarity
    std::vector<float> normChroma(static_cast<size_t>(numFrames) * 12, 0.0f);
    for (int t = 0; t < numFrames; ++t) {
        const float* src = chromaFlat.data() + static_cast<size_t>(t) * 12;
        float norm2 = 0.0f;
        for (int c = 0; c < 12; ++c) norm2 += src[c] * src[c];
        if (norm2 <= 1e-10f) continue;
        float invNorm = 1.0f / std::sqrt(norm2);
        float* dst = normChroma.data() + static_cast<size_t>(t) * 12;
        for (int c = 0; c < 12; ++c) dst[c] = src[c] * invNorm;
    }

    float safeBpm = (bpm >= 40.0f && bpm <= 240.0f) ? bpm : 120.0f;
    constexpr int kNumTestBeats = 12;
    float secondsToTest = static_cast<float>(kNumTestBeats) / (safeBpm / 60.0f);
    int testOffsetFrames = static_cast<int>(secondsToTest * sampleRate / hopSize);
    if (testOffsetFrames > numFrames) testOffsetFrames = numFrames / 4;
    if (testOffsetFrames < 2) testOffsetFrames = 2;

    // Prune candidates when count is large (aligned with PyMusicLooper)
    if (candidates.size() >= 100) {
        std::vector<float> noteVals, loudVals;
        noteVals.reserve(candidates.size());
        loudVals.reserve(candidates.size());
        for (const auto& lp : candidates) {
            if (lp.noteDiff > 1e-3f) noteVals.push_back(lp.noteDiff);
            if (lp.loudnessDiff > 1e-3f) loudVals.push_back(lp.loudnessDiff);
        }
        if (noteVals.size() > 3 && loudVals.size() > 3) {
            auto noteMid = noteVals.begin() + (noteVals.size() * 3) / 4;
            std::nth_element(noteVals.begin(), noteMid, noteVals.end());
            float noteThresh = *noteMid;

            auto loudMid = loudVals.begin() + loudVals.size() / 2;
            std::nth_element(loudVals.begin(), loudMid, loudVals.end());
            float dbThresh = std::max(2.0f, *loudMid);

            std::vector<LoopPoint> filtered;
            filtered.reserve(candidates.size());
            for (const auto& lp : candidates) {
                if (lp.loudnessDiff <= dbThresh && lp.noteDiff <= noteThresh)
                    filtered.push_back(lp);
            }
            if (!filtered.empty()) {
                candidates = std::move(filtered);
                LF_LOG("[scoreCandidates] pruned to %zu (note<=%.4f loud<=%.2f dB)",
                       candidates.size(), noteThresh, dbThresh);
            }
        }
    }

    float weightStart = std::max(2.0f, static_cast<float>(testOffsetFrames) / static_cast<float>(kNumTestBeats));
    std::vector<float> weights(static_cast<size_t>(testOffsetFrames));
    geometricWeights(testOffsetFrames, weights.data(), weightStart, 1.0f);

    std::vector<float> revWeights = weights;
    std::reverse(revWeights.begin(), revWeights.end());

    const int minValidFrames = std::max(1, testOffsetFrames / 4);
    const int boundaryWinFrames = std::max(2, static_cast<int>(kBoundaryLoudnessWindowSec * sampleRate / hopSize));
    const int macroWinFrames    = std::max(4, static_cast<int>(kMacroLoudnessWindowSec * sampleRate / hopSize));

    auto evalCandidate = [&](const LoopPoint& lp, int stride) -> float {
        int b1 = lp.loopStartFrame;
        int b2 = lp.loopEndFrame;
        if (b1 < 0 || b1 >= numFrames || b2 < 0 || b2 >= numFrames) {
            return 0.0f;
        }

        // 1. Lookahead similarity
        int maxLA = std::min(testOffsetFrames, std::min(numFrames - b1, numFrames - b2));
        float laScore = 0.0f;
        if (maxLA > 0) {
            float sum = 0.0f, wSum = 0.0f;
            if (maxLA >= minValidFrames) {
                for (int i = 0; i < maxLA; i += stride) {
                    const float* ca = normChroma.data() + static_cast<size_t>(b1 + i) * 12;
                    const float* cb = normChroma.data() + static_cast<size_t>(b2 + i) * 12;
                    float w = weights[static_cast<size_t>(i)];
                    sum  += dotProduct12(ca, cb) * w;
                    wSum += w;
                }
            } else {
                for (int i = 0; i < maxLA; i += stride) {
                    const float* ca = normChroma.data() + static_cast<size_t>(b1 + i) * 12;
                    const float* cb = normChroma.data() + static_cast<size_t>(b2 + i) * 12;
                    sum += dotProduct12(ca, cb) * weights[static_cast<size_t>(i)];
                }
                for (int i = 0; i < minValidFrames; i += stride)
                    wSum += weights[static_cast<size_t>(i)];
            }
            if (wSum > 0.0f) laScore = sum / wSum;
        }

        // 2. Lookbehind similarity
        int maxLB = std::min(testOffsetFrames, std::min(b1, b2));
        float lbScore = 0.0f;
        if (maxLB > 0) {
            int b1s = b1 - maxLB;
            int b2s = b2 - maxLB;
            float sum = 0.0f, wSum = 0.0f;
            if (maxLB >= minValidFrames) {
                int wOff = testOffsetFrames - maxLB;
                for (int i = 0; i < maxLB; i += stride) {
                    const float* ca = normChroma.data() + static_cast<size_t>(b1s + i) * 12;
                    const float* cb = normChroma.data() + static_cast<size_t>(b2s + i) * 12;
                    float w = revWeights[static_cast<size_t>(wOff + i)];
                    sum  += dotProduct12(ca, cb) * w;
                    wSum += w;
                }
            } else {
                int wOff = testOffsetFrames - maxLB;
                for (int i = 0; i < maxLB; i += stride) {
                    const float* ca = normChroma.data() + static_cast<size_t>(b1s + i) * 12;
                    const float* cb = normChroma.data() + static_cast<size_t>(b2s + i) * 12;
                    sum += dotProduct12(ca, cb) * revWeights[static_cast<size_t>(wOff + i)];
                }
                int minOff = testOffsetFrames - minValidFrames;
                for (int i = minOff; i < testOffsetFrames; i += stride)
                    wSum += revWeights[static_cast<size_t>(i)];
            }
            if (wSum > 0.0f) lbScore = sum / wSum;
        }

        // 3. Perceptual boundary loudness-jump penalties (200 ms)
        if (loudnessCsum.size() > 1) {
            float postJump = boundaryLoudnessDiffDb(
                b1, b2, loudnessCsum, boundaryWinFrames, true, lp.loudnessDiff);
            float preJump = boundaryLoudnessDiffDb(
                b1, b2, loudnessCsum, boundaryWinFrames, false, lp.loudnessDiff);

            laScore = std::max(0.0f, laScore - quadraticBoundedPenalty(
                postJump, kBoundaryLoudnessPenaltyCap, kBoundaryLoudnessRefDb));
            lbScore = std::max(0.0f, lbScore - quadraticBoundedPenalty(
                preJump, kBoundaryLoudnessPenaltyCap, kBoundaryLoudnessRefDb));
        }

        // 4. Bidirectional continuity blend
        float bestDir  = std::max(laScore, lbScore);
        float otherDir = std::min(laScore, lbScore);
        float score = (1.0f - kBidirectionalBlendWeight) * bestDir +
                      kBidirectionalBlendWeight * otherDir;

        // 5. Macroscopic (~1 s) across-boundary loudness-cliff penalty
        if (loudnessCsum.size() > 1) {
            float cliffDb = macroLoudnessCliffDb(b1, b2, loudnessCsum, macroWinFrames);
            if (cliffDb > 0.0f) {
                score = std::max(0.0f, score - quadraticBoundedPenalty(
                    cliffDb, kMacroLoudnessPenaltyCap, kMacroLoudnessRefDb));
            }
        }

        return score;
    };

    // Coarse-to-fine scoring when candidate count is large (> 1000)
    constexpr int kCoarseTrigger = 1000;
    constexpr int kCoarseKeep    = 600;
    constexpr int kCoarseStride  = 4;

    if (static_cast<int>(candidates.size()) > kCoarseTrigger && testOffsetFrames >= 16) {
        const int nCoarse = static_cast<int>(candidates.size());
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(lfOmpThreads())
#endif
        for (int idx = 0; idx < nCoarse; ++idx) {
            candidates[static_cast<size_t>(idx)].score =
                evalCandidate(candidates[static_cast<size_t>(idx)], kCoarseStride);
        }

        std::nth_element(candidates.begin(), candidates.begin() + kCoarseKeep, candidates.end(),
                         [](const LoopPoint& a, const LoopPoint& b) {
                             return a.score > b.score;
                         });
        candidates.resize(static_cast<size_t>(kCoarseKeep));
    }

    const int numCand = static_cast<int>(candidates.size());
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(lfOmpThreads())
#endif
    for (int idx = 0; idx < numCand; ++idx) {
        candidates[static_cast<size_t>(idx)].score =
            evalCandidate(candidates[static_cast<size_t>(idx)], 1);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const LoopPoint& a, const LoopPoint& b) {
                  if (a.score != b.score) return a.score > b.score;
                  if (a.loudnessDiff != b.loudnessDiff) return a.loudnessDiff < b.loudnessDiff;
                  return a.noteDiff < b.noteDiff;
              });
}

// ---- Duration prioritization ----

void LoopFinder::prioritizeDuration(std::vector<LoopPoint>& candidates) {
    if (candidates.size() <= 1) return;

    std::vector<float> scoreVals, loudVals;
    scoreVals.reserve(candidates.size());
    loudVals.reserve(candidates.size());
    for (const auto& lp : candidates) {
        scoreVals.push_back(lp.score);
        loudVals.push_back(lp.loudnessDiff);
    }

    auto score90 = scoreVals.begin() + (scoreVals.size() * 9) / 10;
    std::nth_element(scoreVals.begin(), score90, scoreVals.end());
    constexpr float kDurationScoreTolerance = 1e-4f;
    float scoreThreshold = std::max(*score90, candidates[0].score - kDurationScoreTolerance);

    auto loudMid = loudVals.begin() + loudVals.size() / 2;
    std::nth_element(loudVals.begin(), loudMid, loudVals.end());
    float dbThreshold = *loudMid;

    int bestDurationIdx = 0;
    int64_t bestDuration = 0;

    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        if (candidates[static_cast<size_t>(i)].score < scoreThreshold) break;
        if (candidates[static_cast<size_t>(i)].loudnessDiff > dbThreshold) continue;
        int64_t dur = candidates[static_cast<size_t>(i)].loopEnd -
                      candidates[static_cast<size_t>(i)].loopStart;
        if (dur > bestDuration) {
            bestDuration = dur;
            bestDurationIdx = i;
        }
    }

    if (bestDurationIdx > 0) {
        LoopPoint best = candidates[static_cast<size_t>(bestDurationIdx)];
        candidates.erase(candidates.begin() + bestDurationIdx);
        candidates.insert(candidates.begin(), best);
    }
}

// ---- Main analysis pipeline ----

std::vector<LoopPoint> LoopFinder::analyze(const PCMData& audio, const Config& config) {
    if (audio.samples.empty() || audio.sampleRate <= 0) return {};

    const float* playbackPtr = audio.playbackSamples.empty()
                               ? audio.samples.data()
                               : audio.playbackSamples.data();
    const int64_t playbackFrames = audio.playbackSamples.empty()
                                   ? static_cast<int64_t>(audio.samples.size())
                                   : audio.totalSamples;
    const int playbackChannels = audio.playbackSamples.empty() ? 1 : audio.numChannels;
    const int64_t trimStart = audio.playbackSamples.empty() ? 0 : audio.trimStart;

    return analyzeImpl(audio.samples.data(),
                       static_cast<int>(audio.samples.size()),
                       playbackPtr, playbackFrames, playbackChannels,
                       trimStart, audio.sampleRate, config);
}

std::vector<LoopPoint> LoopFinder::analyzePCM(const float* interleavedPcm, int64_t numFrames,
                                              int sampleRate, int channels,
                                              const Config& config) {
    if (!interleavedPcm || numFrames <= 0 || sampleRate <= 0 || channels <= 0) return {};

    std::vector<float> mono;
    int64_t trimStart = 0;
    AudioDecoder::prepareMonoFromInterleaved(interleavedPcm, numFrames, channels, mono, trimStart);
    if (mono.empty()) return {};

    return analyzeImpl(mono.data(),
                       static_cast<int>(mono.size()),
                       interleavedPcm, numFrames, channels,
                       trimStart, sampleRate, config);
}

std::vector<LoopPoint> LoopFinder::analyze(const float* monoSignal, int signalLen,
                                           int sampleRate, const Config& config) {
    if (!monoSignal || signalLen <= 0 || sampleRate <= 0) return {};
    return analyzeImpl(monoSignal, signalLen,
                       monoSignal, static_cast<int64_t>(signalLen), 1,
                       0, sampleRate, config);
}

std::vector<LoopPoint> LoopFinder::analyzeImpl(const float* monoSignal, int signalLen,
                                               const float* playbackInterleaved,
                                               int64_t playbackFrames, int playbackChannels,
                                               int64_t trimStart, int sampleRate,
                                               const Config& config) {
    std::vector<LoopPoint> results;
    auto t0 = std::chrono::high_resolution_clock::now();
    auto t1 = t0;

    const int nFFT = config.nFFT;
    const int hopSize = config.hopSize;
    if (nFFT < 32 || (nFFT % 32) != 0 || hopSize <= 0 || signalLen <= 0) return results;

    const int numFreqBins = nFFT / 2 + 1;
    const int numFrames   = signalLen / hopSize + 1;
    if (numFrames <= 0) return results;

    // Precompute A-weighting linear coefficients
    std::vector<float> aWeightLin(static_cast<size_t>(numFreqBins), 1e-8f);
    float maxAWeightLin = 1e-8f;
    double sumAWeightLin = 1e-8;
    for (int k = 1; k < numFreqBins; ++k) {
        float freq = (k * sampleRate) / static_cast<float>(nFFT);
        float f2 = freq * freq;
        float numA = 12194.0f * 12194.0f * f2 * f2;
        float denA = (f2 + 20.6f * 20.6f) *
                     std::sqrt((f2 + 107.7f * 107.7f) * (f2 + 737.9f * 737.9f)) *
                     (f2 + 12194.0f * 12194.0f);
        float linA = (denA > 0.0f) ? (numA / denA) : 0.0f;
        float dbA = (linA > 1e-20f)
            ? std::max(-80.0f, 2.0f + 20.0f * std::log10(linA))
            : -80.0f;
        float w = std::pow(10.0f, dbA / 10.0f);
        aWeightLin[static_cast<size_t>(k)] = w;
        if (w > maxAWeightLin) maxAWeightLin = w;
        sumAWeightLin += static_cast<double>(w);
    }

    std::vector<float> chromaFlat(static_cast<size_t>(numFrames) * ChromaExtractor::NUM_CHROMA, 0.0f);
    std::vector<float> framePeakDb(static_cast<size_t>(numFrames), -80.0f);
    std::vector<double> loudnessCsum(static_cast<size_t>(numFrames) + 1, 0.0);
    std::vector<int> beatFrames;
    float bpm = 120.0f;

    if (!config.useHPSS) {
        // ---- Fused single-pass streaming STFT + Chroma + Loudness + Spectral Flux ----
        // Zero 2D powerSpec allocation (saves ~78 MB DRAM & ~420 MB memory traffic on a 4-min track).
        auto* setup = pffft::pffft_new_setup(nFFT, pffft::PFFFT_REAL);
        if (!setup) return results;

        std::vector<float> hannWindow(static_cast<size_t>(nFFT));
        constexpr float kTwoPi = 6.28318530717958647692f;
        for (int i = 0; i < nFFT; ++i) {
            hannWindow[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(kTwoPi * i / nFFT));
        }

        ChromaExtractor::Filterbank chromaFb;
        ChromaExtractor::buildFilterbank(numFreqBins, sampleRate, nFFT, chromaFb);

        const int halfFFT = nFFT / 2;
        const int fluxMaxBin = std::min(numFreqBins - 1,
                                        std::max(2, static_cast<int>(8000.0f * nFFT / sampleRate)));

        std::vector<float> rawPeakLin(static_cast<size_t>(numFrames), 0.0f);
        std::vector<double> rawFrameEnergy(static_cast<size_t>(numFrames), 0.0);
        std::vector<float> flux(static_cast<size_t>(numFrames), 0.0f);
        float maxPower = 1e-10f;

        auto computeSingleFramePower = [&](int frame, float* inBuf, float* outBuf,
                                           float* workBuf, float* specOut) {
            int start = frame * hopSize - halfFFT;
            if (start >= 0 && start + nFFT <= signalLen) {
                const float* sig = monoSignal + start;
                const float* win = hannWindow.data();
                for (int i = 0; i < nFFT; ++i) inBuf[i] = sig[i] * win[i];
            } else {
                std::memset(inBuf, 0, static_cast<size_t>(nFFT) * sizeof(float));
                int iLo = std::max(0, -start);
                int iHi = std::min(nFFT, signalLen - start);
                const float* win = hannWindow.data();
                for (int i = iLo; i < iHi; ++i) inBuf[i] = monoSignal[start + i] * win[i];
            }

            pffft::pffft_transform_ordered(setup, inBuf, outBuf, workBuf, pffft::PFFFT_FORWARD);

            specOut[0] = outBuf[0] * outBuf[0];
            specOut[halfFFT] = outBuf[1] * outBuf[1];
            for (int k = 1; k < halfFFT; ++k) {
                float re = outBuf[2 * k];
                float im = outBuf[2 * k + 1];
                specOut[k] = re * re + im * im;
            }
        };

#ifdef _OPENMP
        #pragma omp parallel num_threads(lfOmpThreads())
        {
            const int tid = omp_get_thread_num();
            const int nThreads = omp_get_num_threads();
            const int tStart = static_cast<int>((static_cast<int64_t>(tid) * numFrames) / nThreads);
            const int tEnd   = static_cast<int>((static_cast<int64_t>(tid + 1) * numFrames) / nThreads);

            float* inBuf   = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
            float* outBuf  = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
            float* workBuf = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
            std::vector<float> specA(static_cast<size_t>(numFreqBins));
            std::vector<float> specB(static_cast<size_t>(numFreqBins));
            float* curSpec  = specA.data();
            float* prevSpec = specB.data();

            float localMaxPower = 1e-10f;

            if (tStart < tEnd) {
                if (tStart > 0) {
                    computeSingleFramePower(tStart - 1, inBuf, outBuf, workBuf, prevSpec);
                }

                for (int t = tStart; t < tEnd; ++t) {
                    computeSingleFramePower(t, inBuf, outBuf, workBuf, curSpec);

                    // Chroma directly from L1-resident curSpec
                    ChromaExtractor::extractFrame(
                        chromaFb, curSpec, chromaFlat.data() + static_cast<size_t>(t) * ChromaExtractor::NUM_CHROMA);

                    // Loudness (A-weighted peak + linear energy) & maxPower
                    float peakLin = 0.0f;
                    double energySum = 0.0;
                    for (int k = 0; k < numFreqBins; ++k) {
                        float p = curSpec[k];
                        if (p > localMaxPower) localMaxPower = p;
                        float wp = p * aWeightLin[static_cast<size_t>(k)];
                        if (wp > peakLin) peakLin = wp;
                        energySum += static_cast<double>(wp);
                    }
                    rawPeakLin[static_cast<size_t>(t)] = peakLin;
                    rawFrameEnergy[static_cast<size_t>(t)] = energySum;

                    // Spectral flux directly from L1-resident curSpec & prevSpec
                    if (t > 0) {
                        float fSum = 0.0f;
                        for (int k = 1; k <= fluxMaxBin; ++k) {
                            float c = curSpec[k];
                            float p = prevSpec[k];
                            if (c > p) {
                                fSum += std::log((1.0f + c) / (1.0f + p));
                            }
                        }
                        flux[static_cast<size_t>(t)] = fSum;
                    }

                    std::swap(curSpec, prevSpec);
                }
            }

            pffft::pffft_aligned_free(inBuf);
            pffft::pffft_aligned_free(outBuf);
            pffft::pffft_aligned_free(workBuf);

            #pragma omp critical
            {
                if (localMaxPower > maxPower) maxPower = localMaxPower;
            }
        }
#else
        float* inBuf   = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
        float* outBuf  = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
        float* workBuf = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
        std::vector<float> specA(static_cast<size_t>(numFreqBins));
        std::vector<float> specB(static_cast<size_t>(numFreqBins));
        float* curSpec  = specA.data();
        float* prevSpec = specB.data();

        for (int t = 0; t < numFrames; ++t) {
            computeSingleFramePower(t, inBuf, outBuf, workBuf, curSpec);
            ChromaExtractor::extractFrame(
                chromaFb, curSpec, chromaFlat.data() + static_cast<size_t>(t) * ChromaExtractor::NUM_CHROMA);

            float peakLin = 0.0f;
            double energySum = 0.0;
            for (int k = 0; k < numFreqBins; ++k) {
                float p = curSpec[k];
                if (p > maxPower) maxPower = p;
                float wp = p * aWeightLin[static_cast<size_t>(k)];
                if (wp > peakLin) peakLin = wp;
                energySum += static_cast<double>(wp);
            }
            rawPeakLin[static_cast<size_t>(t)] = peakLin;
            rawFrameEnergy[static_cast<size_t>(t)] = energySum;

            if (t > 0) {
                float fSum = 0.0f;
                for (int k = 1; k <= fluxMaxBin; ++k) {
                    float c = curSpec[k];
                    float p = prevSpec[k];
                    if (c > p) {
                        fSum += std::log((1.0f + c) / (1.0f + p));
                    }
                }
                flux[static_cast<size_t>(t)] = fSum;
            }
            std::swap(curSpec, prevSpec);
        }

        pffft::pffft_aligned_free(inBuf);
        pffft::pffft_aligned_free(outBuf);
        pffft::pffft_aligned_free(workBuf);
#endif

        pffft::pffft_destroy_setup(setup);

        // Apply -80 dB floor in 1D O(numFrames) and build loudness prefix sum
        const float floorPower = std::max(maxPower * 1e-8f, 1e-10f);
        const float floorPeakLin = floorPower * maxAWeightLin;
        const double floorEnergy = static_cast<double>(floorPower) * sumAWeightLin;

        for (int t = 0; t < numFrames; ++t) {
            float peakLin = std::max(rawPeakLin[static_cast<size_t>(t)], floorPeakLin);
            framePeakDb[static_cast<size_t>(t)] = 10.0f * std::log10(std::max(peakLin, 1e-20f));
            double e = std::max(rawFrameEnergy[static_cast<size_t>(t)], floorEnergy);
            loudnessCsum[static_cast<size_t>(t) + 1] = loudnessCsum[static_cast<size_t>(t)] + e;
        }

        t1 = std::chrono::high_resolution_clock::now();
        LF_PERF("Fused(STFT+Chroma+Loud+Flux)", std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
        t0 = t1;

        BeatDetector beatDet;
        if (beatDet.init(hopSize, sampleRate)) {
            beatDet.detectFromFlux(flux, sampleRate, beatFrames, bpm);
        }

        t1 = std::chrono::high_resolution_clock::now();
        LF_PERF("BeatDP", std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
        t0 = t1;
    } else {
        // ---- Optional HPSS path (requires full 2D powerSpec for 2D median filtering) ----
        STFT stft;
        if (!stft.init(nFFT, hopSize)) return results;

        std::vector<float> powerFlat;
        int actualBins = 0, actualFrames = 0;
        stft.computePowerFlat(monoSignal, signalLen, powerFlat, actualBins, actualFrames);
        if (actualBins <= 0 || actualFrames <= 0) return results;

        std::vector<std::vector<float>> power2D(numFreqBins, std::vector<float>(numFrames));
        for (int t = 0; t < numFrames; ++t) {
            const float* src = powerFlat.data() + static_cast<size_t>(t) * numFreqBins;
            for (int k = 0; k < numFreqBins; ++k)
                power2D[k][t] = src[k];
        }
        std::vector<std::vector<float>> harmonic2D;
        HPSS hpss;
        hpss.harmonicOnly(power2D, harmonic2D);

        std::vector<float> chromaPowerFlat(static_cast<size_t>(numFrames) * numFreqBins);
        for (int t = 0; t < numFrames; ++t) {
            float* dst = chromaPowerFlat.data() + static_cast<size_t>(t) * numFreqBins;
            for (int k = 0; k < numFreqBins; ++k)
                dst[k] = harmonic2D[k][t];
        }

        ChromaExtractor chromaExtractor;
        chromaExtractor.extractFlat(chromaPowerFlat.data(), numFreqBins, numFrames,
                                    sampleRate, nFFT, chromaFlat);
        chromaPowerFlat.clear();
        chromaPowerFlat.shrink_to_fit();

        float maxPower = 1e-10f;
        for (float v : powerFlat) {
            if (v > maxPower) maxPower = v;
        }
        const float floorPower = std::max(maxPower * 1e-8f, 1e-10f);
        std::vector<double> frameEnergy(static_cast<size_t>(numFrames), 0.0);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(lfOmpThreads())
#endif
        for (int t = 0; t < numFrames; ++t) {
            const float* spec = powerFlat.data() + static_cast<size_t>(t) * numFreqBins;
            float peakLin = 0.0f;
            double energySum = 0.0;
            for (int k = 0; k < numFreqBins; ++k) {
                float p = std::max(spec[k], floorPower);
                float weightedP = p * aWeightLin[static_cast<size_t>(k)];
                if (weightedP > peakLin) peakLin = weightedP;
                energySum += static_cast<double>(weightedP);
            }
            framePeakDb[static_cast<size_t>(t)] =
                10.0f * std::log10(std::max(peakLin, 1e-20f));
            frameEnergy[static_cast<size_t>(t)] = energySum;
        }
        for (int t = 0; t < numFrames; ++t) {
            loudnessCsum[static_cast<size_t>(t) + 1] =
                loudnessCsum[static_cast<size_t>(t)] + frameEnergy[static_cast<size_t>(t)];
        }

        BeatDetector beatDet;
        if (beatDet.init(hopSize, sampleRate)) {
            beatDet.detectFromPowerSpec(powerFlat.data(), numFreqBins, numFrames,
                                        sampleRate, nFFT, beatFrames, bpm);
        }
    }

    if (config.candidateFrameStep > 0) {
        for (int i = 0; i < numFrames; i += config.candidateFrameStep)
            beatFrames.push_back(i);
    } else if (beatFrames.size() < 16) {
        int step = std::max(1, numFrames / 300);
        for (int i = 0; i < numFrames; i += step)
            beatFrames.push_back(i);
    }

    std::sort(beatFrames.begin(), beatFrames.end());
    beatFrames.erase(std::unique(beatFrames.begin(), beatFrames.end()), beatFrames.end());

    // 6. Loop duration constraints
    int minLoopFrames = static_cast<int>(config.minDurationMultiplier * numFrames);
    if (config.minLoopDurationSec > 0.0f) {
        minLoopFrames = static_cast<int>(config.minLoopDurationSec * sampleRate / config.hopSize);
    }
    minLoopFrames = std::max(1, minLoopFrames);

    int maxLoopFrames = numFrames;
    if (config.maxLoopDurationSec > 0.0f) {
        maxLoopFrames = static_cast<int>(config.maxLoopDurationSec * sampleRate / config.hopSize);
    }

    // 7. Find candidate pairs (with automatic relaxed fallback if strict pass yields 0)
    std::vector<LoopPoint> candidates;
    findCandidatePairs(chromaFlat, numFrames, framePeakDb, beatFrames,
                       minLoopFrames, maxLoopFrames, 0.0875f, 3.5f, candidates);
    if (candidates.empty()) {
        findCandidatePairs(chromaFlat, numFrames, framePeakDb, beatFrames,
                           minLoopFrames, maxLoopFrames, 0.14f, 5.5f, candidates);
    }

    t1 = std::chrono::high_resolution_clock::now();
    LF_PERF("findCandidates", std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    t0 = t1;

    if (candidates.empty()) return results;

    // 8. Score candidates (bidirectional chroma + boundary/macro loudness penalties)
    scoreCandidates(chromaFlat, numFrames, loudnessCsum, bpm,
                    config.hopSize, sampleRate, candidates);

    t1 = std::chrono::high_resolution_clock::now();
    LF_PERF("scoreCandidates", std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    t0 = t1;

    // 9. Frame-level pre-dedup & cap before sample-level transition refinement
    //    Deduplicate near-identical frame pairs (within 3 frames ~35ms < 50ms sample dedup)
    //    so we don't waste refinement work on redundant neighbors.
    if (candidates.size() > 1) {
        deduplicateSamplePairs(candidates, 3);
    }
    const int maxToRefine = std::max(80, config.topN * 12);
    if (static_cast<int>(candidates.size()) > maxToRefine) {
        candidates.resize(static_cast<size_t>(maxToRefine));
    }

    // 10. Convert to original sample coordinates & parallel multi-channel transition refinement
    const int numRefine = static_cast<int>(candidates.size());
    if (config.enableTransitionRefine && playbackInterleaved && playbackFrames >= 4) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(lfOmpThreads())
        {
            RefineScratch scratch;
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < numRefine; ++i) {
                auto& lp = candidates[static_cast<size_t>(i)];
                int64_t rawStart = static_cast<int64_t>(lp.loopStartFrame) * config.hopSize + trimStart;
                int64_t rawEnd   = static_cast<int64_t>(lp.loopEndFrame) * config.hopSize + trimStart;
                refineLoopTransition(playbackInterleaved, playbackFrames, playbackChannels,
                                     sampleRate, rawStart, rawEnd, scratch, lp.loopStart, lp.loopEnd);
            }
        }
#else
        RefineScratch scratch;
        for (int i = 0; i < numRefine; ++i) {
            auto& lp = candidates[static_cast<size_t>(i)];
            int64_t rawStart = static_cast<int64_t>(lp.loopStartFrame) * config.hopSize + trimStart;
            int64_t rawEnd   = static_cast<int64_t>(lp.loopEndFrame) * config.hopSize + trimStart;
            refineLoopTransition(playbackInterleaved, playbackFrames, playbackChannels,
                                 sampleRate, rawStart, rawEnd, scratch, lp.loopStart, lp.loopEnd);
        }
#endif
    } else {
        for (int i = 0; i < numRefine; ++i) {
            auto& lp = candidates[static_cast<size_t>(i)];
            int64_t rawStart = static_cast<int64_t>(lp.loopStartFrame) * config.hopSize + trimStart;
            int64_t rawEnd   = static_cast<int64_t>(lp.loopEndFrame) * config.hopSize + trimStart;
            lp.loopStart = std::max<int64_t>(0, std::min(rawStart, std::max<int64_t>(0, playbackFrames - 1)));
            lp.loopEnd   = std::max<int64_t>(0, std::min(rawEnd, std::max<int64_t>(0, playbackFrames - 1)));
        }
    }

    // 11. Residual sample-level crackle penalty
    if (config.enableTransitionRefine && playbackInterleaved && playbackFrames >= 4) {
        float playbackPeak = 0.0f;
        const int64_t totalScalars = playbackFrames * static_cast<int64_t>(playbackChannels);
#ifdef _OPENMP
        #pragma omp parallel num_threads(lfOmpThreads())
        {
            float localPeak = 0.0f;
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < totalScalars; ++i) {
                float a = std::abs(playbackInterleaved[i]);
                if (a > localPeak) localPeak = a;
            }
            #pragma omp critical
            {
                if (localPeak > playbackPeak) playbackPeak = localPeak;
            }
        }
#else
        for (int64_t i = 0; i < totalScalars; ++i) {
            float a = std::abs(playbackInterleaved[i]);
            if (a > playbackPeak) playbackPeak = a;
        }
#endif
        if (playbackPeak > 1e-8f) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < numRefine; ++i) {
                auto& lp = candidates[static_cast<size_t>(i)];
                float excess = transitionCrackleExcess(
                    playbackInterleaved, playbackFrames, playbackChannels,
                    playbackPeak, lp.loopStart, lp.loopEnd);
                if (excess > 0.0f) {
                    lp.score = std::max(0.0f, lp.score - quadraticBoundedPenalty(
                        excess, kCracklePenaltyCap, kCrackleRefExcess));
                }
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const LoopPoint& a, const LoopPoint& b) {
                          if (a.score != b.score) return a.score > b.score;
                          if (a.loudnessDiff != b.loudnessDiff) return a.loudnessDiff < b.loudnessDiff;
                          return a.noteDiff < b.noteDiff;
                      });
        }
    }

    // 12. Sample-level proximity deduplication (+/- 50 ms)
    int64_t dedupTolSamples = std::max<int64_t>(1, static_cast<int64_t>(std::llround(kDedupProximitySec * sampleRate)));
    deduplicateSamplePairs(candidates, dedupTolSamples);

    t1 = std::chrono::high_resolution_clock::now();
    LF_PERF("refine+crackle", std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    t0 = t1;

    // 13. Prioritize longer loops among near-tied top candidates
    if (config.prioritizeDuration) {
        prioritizeDuration(candidates);
    }

    // 14. Return top N
    int topN = std::min(config.topN, static_cast<int>(candidates.size()));
    results.assign(candidates.begin(), candidates.begin() + topN);
    return results;
}

} // namespace loopfinder
