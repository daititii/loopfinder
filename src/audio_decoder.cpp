#include "loopfinder/audio_decoder.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define strcasecmp _stricmp
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#define DR_FLAC_IMPLEMENTATION
#include "dr_flac.h"
#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"
#include "stb_vorbis.c"

#ifdef LOOPFINDER_DEBUG
#define LF_DECODER_PERF(step, start, end) \
    std::fprintf(stderr, "[audio_decoder] %s: %lld ms\n", step, \
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>((end) - (start)).count()))
#else
#define LF_DECODER_PERF(step, start, end) ((void)0)
#endif

namespace loopfinder {

namespace {

#ifdef _WIN32
std::wstring pathToWide(const char* path) {
    if (!path || !path[0]) return {};
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
    UINT cp = CP_UTF8;
    if (len <= 0) {
        cp = CP_ACP;
        len = MultiByteToWideChar(cp, 0, path, -1, nullptr, 0);
    }
    if (len <= 0) return {};
    std::wstring wide(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(cp, 0, path, -1, &wide[0], len);
    if (!wide.empty() && wide.back() == L'\0') wide.pop_back();
    return wide;
}
#endif

bool readFileBytes(const char* path, std::vector<unsigned char>& out) {
    out.clear();
#ifdef _WIN32
    std::wstring wpath = pathToWide(path);
    FILE* f = nullptr;
    if (!wpath.empty()) _wfopen_s(&f, wpath.c_str(), L"rb");
#else
    FILE* f = std::fopen(path, "rb");
#endif
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return false;
    }
    long sz = std::ftell(f);
    if (sz <= 0) {
        std::fclose(f);
        return false;
    }
    std::rewind(f);
    out.resize(static_cast<size_t>(sz));
    size_t readBytes = std::fread(out.data(), 1, out.size(), f);
    std::fclose(f);
    out.resize(readBytes);
    return !out.empty();
}

} // namespace

AudioDecoder::~AudioDecoder() {}

AudioFormat AudioDecoder::detectFormat(const char* filepath) {
    if (!filepath) return AudioFormat::UNKNOWN;
    const char* ext = std::strrchr(filepath, '.');
    if (!ext) return AudioFormat::UNKNOWN;
    if (strcasecmp(ext, ".wav") == 0 || strcasecmp(ext, ".wave") == 0) return AudioFormat::WAV;
    if (strcasecmp(ext, ".flac") == 0) return AudioFormat::FLAC;
    if (strcasecmp(ext, ".mp3") == 0)  return AudioFormat::MP3;
    if (strcasecmp(ext, ".ogg") == 0)  return AudioFormat::OGG;
    return AudioFormat::UNKNOWN;
}

bool AudioDecoder::decode(const char* filepath, PCMData& out) {
    out = PCMData{};
    AudioFormat fmt = detectFormat(filepath);
    switch (fmt) {
        case AudioFormat::WAV:  return decodeWAV(filepath, out);
        case AudioFormat::FLAC: return decodeFLAC(filepath, out);
        case AudioFormat::MP3:  return decodeMP3(filepath, out);
        case AudioFormat::OGG:  return decodeOGG(filepath, out);
        default: return false;
    }
}

void AudioDecoder::prepareMonoFromInterleaved(const float* interleaved, int64_t numFrames,
                                              int channels, std::vector<float>& outMono,
                                              int64_t& outTrimStart) {
    outMono.clear();
    outTrimStart = 0;
    if (!interleaved || numFrames <= 0 || channels <= 0) return;

    constexpr int64_t kHopLen = 512;
    constexpr float   kTopDb  = 40.0f;
    const int64_t numBlocks = (numFrames + kHopLen - 1) / kHopLen;

    // Single-threaded sequential allocation & scan avoids Windows/Android kernel page-fault
    // lock contention across threads on freshly allocated buffers.
    outMono.resize(static_cast<size_t>(numFrames));
    std::vector<double> blockSumSq(static_cast<size_t>(numBlocks), 0.0);
    float maxAbs = 0.0f;
    const float invCh = 1.0f / static_cast<float>(channels);

    // Pass 1: Fused downmix + peak abs + 512-sample block energy (single sequential read)
    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t lo = b * kHopLen;
        int64_t hi = std::min(numFrames, lo + kHopLen);
        double sumSq = 0.0;
        if (channels == 1) {
            for (int64_t i = lo; i < hi; ++i) {
                float v = interleaved[i];
                outMono[static_cast<size_t>(i)] = v;
                float a = std::abs(v);
                if (a > maxAbs) maxAbs = a;
                sumSq += static_cast<double>(v) * v;
            }
        } else if (channels == 2) {
            for (int64_t i = lo; i < hi; ++i) {
                const float* f = interleaved + i * 2;
                float v = (f[0] + f[1]) * 0.5f;
                outMono[static_cast<size_t>(i)] = v;
                float a = std::abs(v);
                if (a > maxAbs) maxAbs = a;
                sumSq += static_cast<double>(v) * v;
            }
        } else {
            for (int64_t i = lo; i < hi; ++i) {
                const float* f = interleaved + i * channels;
                float s = 0.0f;
                for (int ch = 0; ch < channels; ++ch) s += f[ch];
                float v = s * invCh;
                outMono[static_cast<size_t>(i)] = v;
                float a = std::abs(v);
                if (a > maxAbs) maxAbs = a;
                sumSq += static_cast<double>(v) * v;
            }
        }
        blockSumSq[static_cast<size_t>(b)] = sumSq;
    }

    // O(numFrames / 512) silence trim via 4-block sliding sum (exact match to frameLen=2048, hop=512)
    const int64_t numWinFrames = numFrames / kHopLen + 1;
    std::vector<double> winSumSq(static_cast<size_t>(numWinFrames), 0.0);
    double maxWinSumSq = 0.0;
    for (int64_t f = 0; f < numWinFrames; ++f) {
        double s = 0.0;
        for (int64_t d = -2; d <= 1; ++d) {
            int64_t b = f + d;
            if (b >= 0 && b < numBlocks) s += blockSumSq[static_cast<size_t>(b)];
        }
        winSumSq[static_cast<size_t>(f)] = s;
        if (s > maxWinSumSq) maxWinSumSq = s;
    }

    int64_t cutStart = 0;
    int64_t cutEnd   = numFrames;
    if (maxWinSumSq > 1e-20) {
        double threshSq = maxWinSumSq * std::pow(10.0, -static_cast<double>(kTopDb) / 10.0);
        int64_t startFrame = 0;
        while (startFrame < numWinFrames && winSumSq[static_cast<size_t>(startFrame)] <= threshSq)
            ++startFrame;
        int64_t endFrame = numWinFrames - 1;
        while (endFrame >= 0 && winSumSq[static_cast<size_t>(endFrame)] <= threshSq)
            --endFrame;
        if (startFrame < endFrame) {
            cutStart = startFrame * kHopLen;
            cutEnd   = std::min((endFrame + 1) * kHopLen, numFrames);
        }
    }

    outTrimStart = cutStart;
    const int64_t trimmedLen = cutEnd - cutStart;
    const float invMax = (maxAbs > 1e-8f) ? (1.0f / maxAbs) : 1.0f;

    // Pass 2: In-place trim + normalize (no second mono buffer allocation or page faults)
    if (cutStart > 0) {
        for (int64_t i = 0; i < trimmedLen; ++i) {
            outMono[static_cast<size_t>(i)] = outMono[static_cast<size_t>(cutStart + i)] * invMax;
        }
    } else if (maxAbs > 1e-8f) {
        for (int64_t i = 0; i < trimmedLen; ++i) {
            outMono[static_cast<size_t>(i)] *= invMax;
        }
    }
    outMono.resize(static_cast<size_t>(trimmedLen));
}

void AudioDecoder::finalizeFromInterleaved(std::vector<float>&& interleaved,
                                           int sampleRate, int channels,
                                           int64_t numFrames, PCMData& out) {
#ifdef LOOPFINDER_DEBUG
    auto phaseStart = std::chrono::steady_clock::now();
#endif
    out.sampleRate   = sampleRate;
    out.numChannels  = channels;
    out.totalSamples = numFrames;
    out.trimStart    = 0;

    interleaved.resize(static_cast<size_t>(numFrames) * static_cast<size_t>(channels));
    prepareMonoFromInterleaved(interleaved.data(), numFrames, channels, out.samples, out.trimStart);
    out.playbackSamples = std::move(interleaved);

#ifdef LOOPFINDER_DEBUG
    auto phaseEnd = std::chrono::steady_clock::now();
    LF_DECODER_PERF("fusedPreprocess", phaseStart, phaseEnd);
#endif
}

bool AudioDecoder::decodeWAV(const char* path, PCMData& out) {
    drwav wav;
#ifdef _WIN32
    std::wstring wpath = pathToWide(path);
    if (wpath.empty() || !drwav_init_file_w(&wav, wpath.c_str(), nullptr)) return false;
#else
    if (!drwav_init_file(&wav, path, nullptr)) return false;
#endif

    const int sampleRate = static_cast<int>(wav.sampleRate);
    const int channels   = static_cast<int>(wav.channels);
    const drwav_uint64 totalFrames = wav.totalPCMFrameCount;
    if (sampleRate <= 0 || channels <= 0 || totalFrames == 0) {
        drwav_uninit(&wav);
        return false;
    }

    std::vector<float> interleaved(static_cast<size_t>(totalFrames) * channels);
    drwav_uint64 framesRead = drwav_read_pcm_frames_f32(&wav, totalFrames, interleaved.data());
    drwav_uninit(&wav);
    if (framesRead == 0) return false;

    finalizeFromInterleaved(std::move(interleaved), sampleRate, channels,
                            static_cast<int64_t>(framesRead), out);
    return !out.samples.empty();
}

bool AudioDecoder::decodeFLAC(const char* path, PCMData& out) {
#ifdef LOOPFINDER_DEBUG
    auto readStart = std::chrono::steady_clock::now();
#endif
    std::vector<unsigned char> fileBytes;
    if (!readFileBytes(path, fileBytes)) return false;

    drflac* flac = drflac_open_memory(fileBytes.data(), fileBytes.size(), nullptr);
    if (!flac) return false;

    const int sampleRate = static_cast<int>(flac->sampleRate);
    const int channels   = static_cast<int>(flac->channels);
    const drflac_uint64 totalFrames = flac->totalPCMFrameCount;
    if (sampleRate <= 0 || channels <= 0 || totalFrames == 0) {
        drflac_close(flac);
        return false;
    }

    std::vector<float> interleaved(static_cast<size_t>(totalFrames) * channels);
    drflac_uint64 framesRead = 0;

#ifdef _OPENMP
    constexpr drflac_uint64 kMinParallelFrames = 262144;  // ~6s at 44.1 kHz
    const int numChunks = (totalFrames >= kMinParallelFrames)
                          ? std::min(4, omp_get_max_threads())
                          : 1;
    if (numChunks >= 2) {
        drflac_close(flac);
        flac = nullptr;

        std::atomic<bool> parallelOk{true};
        #pragma omp parallel num_threads(numChunks)
        {
            const int tid = omp_get_thread_num();
            const int nT  = omp_get_num_threads();
            const drflac_uint64 startFrame = (totalFrames * static_cast<drflac_uint64>(tid)) / static_cast<drflac_uint64>(nT);
            const drflac_uint64 endFrame   = (totalFrames * static_cast<drflac_uint64>(tid + 1)) / static_cast<drflac_uint64>(nT);
            const drflac_uint64 wantFrames = endFrame - startFrame;

            if (wantFrames > 0 && parallelOk.load(std::memory_order_relaxed)) {
                drflac* tf = drflac_open_memory(fileBytes.data(), fileBytes.size(), nullptr);
                if (!tf) {
                    parallelOk.store(false, std::memory_order_relaxed);
                } else {
                    bool ok = true;
                    if (startFrame > 0 && !drflac_seek_to_pcm_frame(tf, startFrame)) {
                        ok = false;
                    }
                    if (ok) {
                        float* dst = interleaved.data() + static_cast<size_t>(startFrame) * channels;
                        drflac_uint64 got = drflac_read_pcm_frames_f32(tf, wantFrames, dst);
                        if (got != wantFrames) ok = false;
                    }
                    drflac_close(tf);
                    if (!ok) parallelOk.store(false, std::memory_order_relaxed);
                }
            }
        }

        if (parallelOk.load(std::memory_order_relaxed)) {
            framesRead = totalFrames;
        } else {
            // Seamless single-threaded fallback for non-seekable streams
            flac = drflac_open_memory(fileBytes.data(), fileBytes.size(), nullptr);
            if (!flac) return false;
            framesRead = drflac_read_pcm_frames_f32(flac, totalFrames, interleaved.data());
            drflac_close(flac);
            flac = nullptr;
        }
    } else
#endif
    {
        framesRead = drflac_read_pcm_frames_f32(flac, totalFrames, interleaved.data());
        drflac_close(flac);
        flac = nullptr;
    }

    // Release compressed file bytes before mono preprocessing to reduce peak memory
    fileBytes.clear();
    fileBytes.shrink_to_fit();

#ifdef LOOPFINDER_DEBUG
    auto readEnd = std::chrono::steady_clock::now();
    LF_DECODER_PERF("flacRead", readStart, readEnd);
#endif
    if (framesRead == 0) return false;

    finalizeFromInterleaved(std::move(interleaved), sampleRate, channels,
                            static_cast<int64_t>(framesRead), out);
    return !out.samples.empty();
}

bool AudioDecoder::decodeMP3(const char* path, PCMData& out) {
    drmp3 mp3;
#ifdef _WIN32
    std::wstring wpath = pathToWide(path);
    if (wpath.empty() || !drmp3_init_file_w(&mp3, wpath.c_str(), nullptr)) return false;
#else
    if (!drmp3_init_file(&mp3, path, nullptr)) return false;
#endif

    const int sampleRate = static_cast<int>(mp3.sampleRate);
    const int channels   = static_cast<int>(mp3.channels);
    const drmp3_uint64 estFrames = drmp3_get_pcm_frame_count(&mp3);
    if (sampleRate <= 0 || channels <= 0 || estFrames == 0) {
        drmp3_uninit(&mp3);
        return false;
    }

    std::vector<float> interleaved(static_cast<size_t>(estFrames) * channels);
    drmp3_uint64 framesRead = drmp3_read_pcm_frames_f32(&mp3, estFrames, interleaved.data());
    drmp3_uninit(&mp3);
    if (framesRead == 0) return false;

    finalizeFromInterleaved(std::move(interleaved), sampleRate, channels,
                            static_cast<int64_t>(framesRead), out);
    return !out.samples.empty();
}

bool AudioDecoder::decodeOGG(const char* path, PCMData& out) {
    std::vector<unsigned char> bytes;
    if (!readFileBytes(path, bytes)) return false;

    int channels = 0, sampleRate = 0;
    short* raw = nullptr;
    int numFrames = stb_vorbis_decode_memory(
        bytes.data(), static_cast<int>(bytes.size()), &channels, &sampleRate, &raw);
    if (numFrames <= 0 || !raw || channels <= 0 || sampleRate <= 0) {
        if (raw) free(raw);
        return false;
    }

    const size_t totalScalars = static_cast<size_t>(numFrames) * static_cast<size_t>(channels);
    std::vector<float> interleaved(totalScalars);
    constexpr float kInvShort = 1.0f / 32768.0f;
    for (size_t i = 0; i < totalScalars; ++i)
        interleaved[i] = static_cast<float>(raw[i]) * kInvShort;
    free(raw);

    finalizeFromInterleaved(std::move(interleaved), sampleRate, channels,
                            static_cast<int64_t>(numFrames), out);
    return !out.samples.empty();
}

void AudioDecoder::normalize(std::vector<float>& samples) {
    float maxAbs = 0.0f;
#ifdef _OPENMP
    #pragma omp parallel
    {
        float localMaxAbs = 0.0f;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(samples.size()); ++i)
            localMaxAbs = std::max(localMaxAbs, std::abs(samples[static_cast<size_t>(i)]));
        #pragma omp critical
        maxAbs = std::max(maxAbs, localMaxAbs);
    }
#else
    for (float s : samples)
        maxAbs = std::max(maxAbs, std::abs(s));
#endif
    if (maxAbs > 1e-8f) {
        float invMax = 1.0f / maxAbs;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(samples.size()); ++i)
            samples[static_cast<size_t>(i)] *= invMax;
    }
}

void AudioDecoder::trimSilence(std::vector<float>& samples, int64_t& trimStart) {
    trimStart = 0;
    constexpr int frameLen = 2048;
    constexpr int hopLen = 512;
    constexpr float topDb = 40.0f;

    if (samples.empty()) return;

    const int64_t samplesSize = static_cast<int64_t>(samples.size());
    const int64_t numFrames = samplesSize / hopLen + 1;
    std::vector<float> rmsPerFrame(static_cast<size_t>(numFrames), 0.0f);
    float refRms = 0.0f;

#ifdef _OPENMP
    #pragma omp parallel
    {
        float localRefRms = 0.0f;
        #pragma omp for schedule(static)
        for (int64_t f = 0; f < numFrames; ++f) {
            float sumSq = 0.0f;
            int64_t start = f * hopLen - frameLen / 2;
            int64_t lo = std::max<int64_t>(0, start);
            int64_t hi = std::min<int64_t>(samplesSize, start + frameLen);
            for (int64_t idx = lo; idx < hi; ++idx) {
                float v = samples[static_cast<size_t>(idx)];
                sumSq += v * v;
            }
            float rms = std::sqrt(sumSq / frameLen);
            rmsPerFrame[static_cast<size_t>(f)] = rms;
            localRefRms = std::max(localRefRms, rms);
        }
        #pragma omp critical
        refRms = std::max(refRms, localRefRms);
    }
#else
    for (int64_t f = 0; f < numFrames; ++f) {
        float sumSq = 0.0f;
        int64_t start = f * hopLen - frameLen / 2;
        int64_t lo = std::max<int64_t>(0, start);
        int64_t hi = std::min<int64_t>(samplesSize, start + frameLen);
        for (int64_t idx = lo; idx < hi; ++idx) {
            float v = samples[static_cast<size_t>(idx)];
            sumSq += v * v;
        }
        float rms = std::sqrt(sumSq / frameLen);
        rmsPerFrame[static_cast<size_t>(f)] = rms;
        refRms = std::max(refRms, rms);
    }
#endif

    if (refRms <= 1e-10f) return;

    float threshold = refRms * std::pow(10.0f, -topDb / 20.0f);

    int64_t startFrame = 0;
    while (startFrame < numFrames && rmsPerFrame[static_cast<size_t>(startFrame)] <= threshold)
        ++startFrame;

    int64_t endFrame = numFrames - 1;
    while (endFrame >= 0 && rmsPerFrame[static_cast<size_t>(endFrame)] <= threshold)
        --endFrame;

    if (startFrame >= endFrame) return;

    int64_t cutStart = startFrame * hopLen;
    int64_t cutEnd = std::min((endFrame + 1) * hopLen, samplesSize);

    trimStart = cutStart;
    std::vector<float> trimmed(samples.begin() + cutStart, samples.begin() + cutEnd);
    samples = std::move(trimmed);
}

} // namespace loopfinder
