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
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#define DR_FLAC_IMPLEMENTATION
#include "dr_flac.h"
#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"
#include "stb_vorbis.c"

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

void AudioDecoder::finalizeFromInterleaved(std::vector<float>&& interleaved,
                                           int sampleRate, int channels,
                                           int64_t numFrames, PCMData& out) {
    out.sampleRate   = sampleRate;
    out.numChannels  = channels;
    out.totalSamples = numFrames;
    out.trimStart    = 0;

    interleaved.resize(static_cast<size_t>(numFrames) * static_cast<size_t>(channels));

    out.samples.resize(static_cast<size_t>(numFrames));
    if (channels == 1) {
        std::copy(interleaved.begin(), interleaved.end(), out.samples.begin());
    } else {
        const float invCh = 1.0f / static_cast<float>(channels);
        for (int64_t i = 0; i < numFrames; ++i) {
            float sum = 0.0f;
            const float* frame = &interleaved[static_cast<size_t>(i) * channels];
            for (int ch = 0; ch < channels; ++ch)
                sum += frame[ch];
            out.samples[static_cast<size_t>(i)] = sum * invCh;
        }
    }

    out.playbackSamples = std::move(interleaved);

    normalize(out.samples);
    trimSilence(out.samples, out.trimStart);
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
#ifdef _WIN32
    std::wstring wpath = pathToWide(path);
    drflac* flac = wpath.empty() ? nullptr : drflac_open_file_w(wpath.c_str(), nullptr);
#else
    drflac* flac = drflac_open_file(path, nullptr);
#endif
    if (!flac) return false;

    const int sampleRate = static_cast<int>(flac->sampleRate);
    const int channels   = static_cast<int>(flac->channels);
    const drflac_uint64 totalFrames = flac->totalPCMFrameCount;
    if (sampleRate <= 0 || channels <= 0 || totalFrames == 0) {
        drflac_close(flac);
        return false;
    }

    std::vector<float> interleaved(static_cast<size_t>(totalFrames) * channels);
    drflac_uint64 framesRead = drflac_read_pcm_frames_f32(flac, totalFrames, interleaved.data());
    drflac_close(flac);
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
    for (float s : samples)
        maxAbs = std::max(maxAbs, std::abs(s));
    if (maxAbs > 1e-8f) {
        float invMax = 1.0f / maxAbs;
        for (float& s : samples) s *= invMax;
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
