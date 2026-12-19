#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "loopfinder/audio_decoder.h"
#include "loopfinder/loop_finder.h"
#include "loopfinder/loopfinder_api.h"

namespace {

std::string formatTime(int64_t samples, int sampleRate) {
    if (sampleRate <= 0) return "00:00.000";
    double sec = static_cast<double>(samples) / static_cast<double>(sampleRate);
    int mins = static_cast<int>(sec / 60.0);
    double rem = sec - mins * 60.0;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%06.3f", mins, rem);
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: loopfinder_test <audio_file> [--hpss] [--no-refine] [--grid=N] [--top=N] [--no-duration-priority]\n";
        return 1;
    }

    using namespace loopfinder;

    auto tStart = std::chrono::high_resolution_clock::now();

    PCMData audio;
    AudioDecoder decoder;
    if (!decoder.decode(argv[1], audio)) {
        std::cerr << "decode failed: " << argv[1] << "\n";
        return 1;
    }

    auto tDecode = std::chrono::high_resolution_clock::now();

    LoopFinder::Config config;
    config.topN = 5;
    bool usePcmApi = false;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--hpss") config.useHPSS = true;
        if (arg == "--no-hpss") config.useHPSS = false;
        if (arg == "--no-refine") config.enableTransitionRefine = false;
        if (arg == "--duration-priority") config.prioritizeDuration = true;
        if (arg == "--no-duration-priority") config.prioritizeDuration = false;
        if (arg == "--pcm") usePcmApi = true;
        if (arg.rfind("--grid=", 0) == 0) config.candidateFrameStep = std::stoi(arg.substr(7));
        if (arg.rfind("--top=", 0) == 0) config.topN = std::stoi(arg.substr(6));
    }

    std::vector<LoopPoint> results;
    if (usePcmApi) {
        std::vector<lf_loop_point_t> pts(static_cast<size_t>(std::max(1, config.topN)));
        int cnt = lf_analyze_pcm(audio.playbackSamples.data(), audio.totalSamples,
                                 audio.sampleRate, audio.numChannels,
                                 config.topN, pts.data(), static_cast<int>(pts.size()));
        if (cnt < 0) {
            std::cerr << "lf_analyze_pcm failed: " << lf_get_last_error() << "\n";
            return 1;
        }
        for (int i = 0; i < cnt; ++i) {
            LoopPoint lp;
            lp.loopStart    = pts[static_cast<size_t>(i)].loopStart;
            lp.loopEnd      = pts[static_cast<size_t>(i)].loopEnd;
            lp.noteDiff     = pts[static_cast<size_t>(i)].noteDiff;
            lp.loudnessDiff = pts[static_cast<size_t>(i)].loudnessDiff;
            lp.score        = pts[static_cast<size_t>(i)].score;
            results.push_back(lp);
        }
    } else {
        LoopFinder finder;
        results = finder.analyze(audio, config);
    }

    auto tEnd = std::chrono::high_resolution_clock::now();
    auto decodeMs  = std::chrono::duration_cast<std::chrono::milliseconds>(tDecode - tStart).count();
    auto analyzeMs = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tDecode).count();

    std::cout << "loaded: " << argv[1]
              << "  sr=" << audio.sampleRate
              << "  ch=" << audio.numChannels
              << "  totalSamples=" << audio.totalSamples
              << "  trimStart=" << audio.trimStart
              << "  decode=" << decodeMs << "ms"
              << "  analyze=" << analyzeMs << "ms\n";

    std::cout << "found " << results.size() << " loop points:\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        double durSec = static_cast<double>(r.loopEnd - r.loopStart) / audio.sampleRate;
        std::cout << "  [" << i << "] start=" << r.loopStart
                  << " end=" << r.loopEnd
                  << " (" << formatTime(r.loopStart, audio.sampleRate)
                  << " -> " << formatTime(r.loopEnd, audio.sampleRate)
                  << ", dur=" << durSec << "s)"
                  << " note=" << r.noteDiff
                  << " loud=" << r.loudnessDiff << "dB"
                  << " score=" << r.score << "\n";
    }

    return 0;
}
