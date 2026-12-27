#include "loopfinder/loopfinder_api.h"
#include "loopfinder/audio_decoder.h"
#include "loopfinder/loop_finder.h"

#include <algorithm>
#include <exception>
#include <new>
#include <string>

static thread_local std::string g_lastError;

int lf_analyze_file(const char* filepath, int topN,
                    lf_loop_point_t* outPoints, int capacity) {
    g_lastError.clear();

    if (!filepath || !outPoints || capacity <= 0) {
        g_lastError = "invalid arguments";
        return -1;
    }

    try {
        loopfinder::PCMData audio;
        loopfinder::AudioDecoder decoder;
        if (!decoder.decode(filepath, audio)) {
            g_lastError = "decode failed";
            return -1;
        }

        loopfinder::LoopFinder::Config config;
        config.topN = std::max(1, topN);

        auto results = loopfinder::LoopFinder().analyze(audio, config);

        if (results.empty()) {
            g_lastError = "no loop points found";
            return 0;
        }

        int count = std::min(capacity, static_cast<int>(results.size()));
        for (int i = 0; i < count; ++i) {
            outPoints[i].loopStart    = results[i].loopStart;
            outPoints[i].loopEnd      = results[i].loopEnd;
            outPoints[i].noteDiff     = results[i].noteDiff;
            outPoints[i].loudnessDiff = results[i].loudnessDiff;
            outPoints[i].score        = results[i].score;
        }

        return count;
    } catch (const std::bad_alloc&) {
        g_lastError = "out of memory";
        return -1;
    } catch (const std::exception& e) {
        g_lastError = e.what() ? e.what() : "internal error";
        return -1;
    } catch (...) {
        g_lastError = "unknown internal error";
        return -1;
    }
}

int lf_analyze_pcm(const float* interleavedPcm, int64_t numFrames,
                   int sampleRate, int channels, int topN,
                   lf_loop_point_t* outPoints, int capacity) {
    g_lastError.clear();

    if (!interleavedPcm || numFrames <= 0 || sampleRate <= 0 ||
        channels <= 0 || !outPoints || capacity <= 0) {
        g_lastError = "invalid arguments";
        return -1;
    }

    try {
        loopfinder::LoopFinder::Config config;
        config.topN = std::max(1, topN);

        auto results = loopfinder::LoopFinder().analyzePCM(
            interleavedPcm, numFrames, sampleRate, channels, config);

        if (results.empty()) {
            g_lastError = "no loop points found";
            return 0;
        }

        int count = std::min(capacity, static_cast<int>(results.size()));
        for (int i = 0; i < count; ++i) {
            outPoints[i].loopStart    = results[i].loopStart;
            outPoints[i].loopEnd      = results[i].loopEnd;
            outPoints[i].noteDiff     = results[i].noteDiff;
            outPoints[i].loudnessDiff = results[i].loudnessDiff;
            outPoints[i].score        = results[i].score;
        }

        return count;
    } catch (const std::bad_alloc&) {
        g_lastError = "out of memory";
        return -1;
    } catch (const std::exception& e) {
        g_lastError = e.what() ? e.what() : "internal error";
        return -1;
    } catch (...) {
        g_lastError = "unknown internal error";
        return -1;
    }
}

const char* lf_get_last_error() {
    return g_lastError.c_str();
}
