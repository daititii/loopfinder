#include "loopfinder/stft.h"

#include "kiss_fftr.h"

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
        kiss_fftr_free(static_cast<kiss_fftr_cfg>(fftCfg_));
        fftCfg_ = nullptr;
    }
    if (hannWindow_) {
        delete[] hannWindow_;
        hannWindow_ = nullptr;
    }
}

bool STFT::init(int nfft, int hop) {
    if (fftCfg_) {
        kiss_fftr_free(static_cast<kiss_fftr_cfg>(fftCfg_));
        fftCfg_ = nullptr;
    }
    if (hannWindow_) {
        delete[] hannWindow_;
        hannWindow_ = nullptr;
    }

    nFFT    = nfft;
    hopSize = hop;

    fftCfg_ = kiss_fftr_alloc(nFFT, 0, nullptr, nullptr);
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
    if (nFrames <= 0 || !signal || !hannWindow_) {
        powerSpec.clear();
        return;
    }

    powerSpec.assign(static_cast<size_t>(nFrames) * static_cast<size_t>(nBins), 0.0f);
    const int halfFFT = nFFT / 2;

#ifdef _OPENMP
    #pragma omp parallel
    {
        kiss_fftr_cfg cfg = kiss_fftr_alloc(nFFT, 0, nullptr, nullptr);
        std::vector<kiss_fft_scalar> in(static_cast<size_t>(nFFT));
        std::vector<kiss_fft_cpx>    out(static_cast<size_t>(nBins));

        #pragma omp for schedule(static)
        for (int frame = 0; frame < nFrames; ++frame) {
            int start = frame * hopSize - halfFFT;
            std::fill(in.begin(), in.end(), 0.0f);

            int iLo = std::max(0, -start);
            int iHi = std::min(nFFT, signalLen - start);
            for (int i = iLo; i < iHi; ++i) {
                in[static_cast<size_t>(i)] = signal[start + i] * hannWindow_[i];
            }

            kiss_fftr(cfg, in.data(), out.data());

            float* dst = powerSpec.data() + static_cast<size_t>(frame) * nBins;
            for (int k = 0; k < nBins; ++k) {
                float re = out[static_cast<size_t>(k)].r;
                float im = out[static_cast<size_t>(k)].i;
                dst[k] = re * re + im * im;
            }
        }

        if (cfg) kiss_fftr_free(cfg);
    }
#else
    std::vector<kiss_fft_scalar> in(static_cast<size_t>(nFFT));
    std::vector<kiss_fft_cpx>    out(static_cast<size_t>(nBins));
    kiss_fftr_cfg cfg = static_cast<kiss_fftr_cfg>(fftCfg_);

    for (int frame = 0; frame < nFrames; ++frame) {
        int start = frame * hopSize - halfFFT;
        std::fill(in.begin(), in.end(), 0.0f);

        int iLo = std::max(0, -start);
        int iHi = std::min(nFFT, signalLen - start);
        for (int i = iLo; i < iHi; ++i) {
            in[static_cast<size_t>(i)] = signal[start + i] * hannWindow_[i];
        }

        kiss_fftr(cfg, in.data(), out.data());

        float* dst = powerSpec.data() + static_cast<size_t>(frame) * nBins;
        for (int k = 0; k < nBins; ++k) {
            float re = out[static_cast<size_t>(k)].r;
            float im = out[static_cast<size_t>(k)].i;
            dst[k] = re * re + im * im;
        }
    }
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
