#include "loopfinder/stft.h"

#include "pffft.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace loopfinder {

STFT::~STFT() {
    if (fftCfg_) {
        pffft::pffft_destroy_setup(static_cast<pffft::PFFFT_Setup*>(fftCfg_));
        fftCfg_ = nullptr;
    }
    if (hannWindow_) {
        delete[] hannWindow_;
        hannWindow_ = nullptr;
    }
}

bool STFT::init(int nfft, int hop) {
    if (fftCfg_) {
        pffft::pffft_destroy_setup(static_cast<pffft::PFFFT_Setup*>(fftCfg_));
        fftCfg_ = nullptr;
    }
    if (hannWindow_) {
        delete[] hannWindow_;
        hannWindow_ = nullptr;
    }

    if (nfft < 32 || (nfft % 32) != 0 || hop <= 0) return false;

    nFFT    = nfft;
    hopSize = hop;

    fftCfg_ = pffft::pffft_new_setup(nFFT, pffft::PFFFT_REAL);
    if (!fftCfg_) return false;

    hannWindow_ = new float[nFFT];
    constexpr float kTwoPi = 6.28318530717958647692f;
    for (int i = 0; i < nFFT; ++i) {
        hannWindow_[i] = 0.5f * (1.0f - std::cos(kTwoPi * i / nFFT));
    }
    return true;
}

int STFT::getNumFrames(int signalLen) const {
    if (signalLen <= 0) return 0;
    return signalLen / hopSize + 1;
}

void STFT::computePowerFlat(const float* signal, int signalLen,
                            std::vector<float>& powerSpec,
                            int& numFreqBins, int& numFrames) {
    int nFrames = getNumFrames(signalLen);
    int nBins   = nFFT / 2 + 1;

    numFreqBins = nBins;
    numFrames   = nFrames;
    if (nFrames <= 0 || !signal || !hannWindow_ || !fftCfg_) {
        powerSpec.clear();
        return;
    }

    powerSpec.resize(static_cast<size_t>(nFrames) * static_cast<size_t>(nBins));
    const int halfFFT = nFFT / 2;
    auto* setup = static_cast<pffft::PFFFT_Setup*>(fftCfg_);

#ifdef _OPENMP
    #pragma omp parallel
    {
        float* in   = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
        float* out  = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
        float* work = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));

        #pragma omp for schedule(static)
        for (int frame = 0; frame < nFrames; ++frame) {
            int start = frame * hopSize - halfFFT;
            if (start >= 0 && start + nFFT <= signalLen) {
                const float* sig = signal + start;
                for (int i = 0; i < nFFT; ++i)
                    in[i] = sig[i] * hannWindow_[i];
            } else {
                std::memset(in, 0, static_cast<size_t>(nFFT) * sizeof(float));
                int iLo = std::max(0, -start);
                int iHi = std::min(nFFT, signalLen - start);
                for (int i = iLo; i < iHi; ++i)
                    in[i] = signal[start + i] * hannWindow_[i];
            }

            pffft::pffft_transform_ordered(setup, in, out, work, pffft::PFFFT_FORWARD);

            float* dst = powerSpec.data() + static_cast<size_t>(frame) * nBins;
            dst[0] = out[0] * out[0];
            dst[halfFFT] = out[1] * out[1];
            for (int k = 1; k < halfFFT; ++k) {
                float re = out[2 * k];
                float im = out[2 * k + 1];
                dst[k] = re * re + im * im;
            }
        }

        pffft::pffft_aligned_free(in);
        pffft::pffft_aligned_free(out);
        pffft::pffft_aligned_free(work);
    }
#else
    float* in   = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
    float* out  = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));
    float* work = static_cast<float*>(pffft::pffft_aligned_malloc(static_cast<size_t>(nFFT) * sizeof(float)));

    for (int frame = 0; frame < nFrames; ++frame) {
        int start = frame * hopSize - halfFFT;
        if (start >= 0 && start + nFFT <= signalLen) {
            const float* sig = signal + start;
            for (int i = 0; i < nFFT; ++i)
                in[i] = sig[i] * hannWindow_[i];
        } else {
            std::memset(in, 0, static_cast<size_t>(nFFT) * sizeof(float));
            int iLo = std::max(0, -start);
            int iHi = std::min(nFFT, signalLen - start);
            for (int i = iLo; i < iHi; ++i)
                in[i] = signal[start + i] * hannWindow_[i];
        }

        pffft::pffft_transform_ordered(setup, in, out, work, pffft::PFFFT_FORWARD);

        float* dst = powerSpec.data() + static_cast<size_t>(frame) * nBins;
        dst[0] = out[0] * out[0];
        dst[halfFFT] = out[1] * out[1];
        for (int k = 1; k < halfFFT; ++k) {
            float re = out[2 * k];
            float im = out[2 * k + 1];
            dst[k] = re * re + im * im;
        }
    }

    pffft::pffft_aligned_free(in);
    pffft::pffft_aligned_free(out);
    pffft::pffft_aligned_free(work);
#endif
}

void STFT::compute(const float* signal, int signalLen,
                   std::vector<std::vector<float>>& magnitude,
                   int& numFreqBins, int& numFrames) {
    std::vector<float> powerFlat;
    computePowerFlat(signal, signalLen, powerFlat, numFreqBins, numFrames);
    magnitude.assign(numFreqBins, std::vector<float>(numFrames, 0.0f));
    for (int t = 0; t < numFrames; ++t) {
        const float* row = powerFlat.data() + static_cast<size_t>(t) * numFreqBins;
        for (int k = 0; k < numFreqBins; ++k)
            magnitude[k][t] = std::sqrt(row[k]);
    }
}

void STFT::computePower(const float* signal, int signalLen,
                        std::vector<std::vector<float>>& powerSpec,
                        int& numFreqBins, int& numFrames) {
    std::vector<float> powerFlat;
    computePowerFlat(signal, signalLen, powerFlat, numFreqBins, numFrames);
    powerSpec.assign(numFreqBins, std::vector<float>(numFrames, 0.0f));
    for (int t = 0; t < numFrames; ++t) {
        const float* row = powerFlat.data() + static_cast<size_t>(t) * numFreqBins;
        for (int k = 0; k < numFreqBins; ++k)
            powerSpec[k][t] = row[k];
    }
}

} // namespace loopfinder
