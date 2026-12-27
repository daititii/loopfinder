#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "loopfinder/audio_decoder.h"
#include "loopfinder/loop_finder.h"

namespace {

using Clock = std::chrono::steady_clock;

struct RunResult {
    double decodeMs = 0.0;
    double analyzeMs = 0.0;
    std::vector<loopfinder::LoopPoint> points;
};

double elapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

bool parseNonNegative(const std::string& text, int& value) {
    try {
        size_t consumed = 0;
        int parsed = std::stoi(text, &consumed);
        if (consumed != text.size() || parsed < 0) return false;
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool sameResults(const std::vector<loopfinder::LoopPoint>& a,
                 const std::vector<loopfinder::LoopPoint>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].loopStart != b[i].loopStart || a[i].loopEnd != b[i].loopEnd ||
            a[i].loopStartFrame != b[i].loopStartFrame ||
            a[i].loopEndFrame != b[i].loopEndFrame ||
            a[i].noteDiff != b[i].noteDiff ||
            a[i].loudnessDiff != b[i].loudnessDiff || a[i].score != b[i].score) {
            return false;
        }
    }
    return true;
}

void printStats(const char* label, std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    const double median = values.size() % 2 == 0
        ? (values[values.size() / 2 - 1] + values[values.size() / 2]) * 0.5
        : values[values.size() / 2];
    std::cout << label << " ms: min=" << values.front()
              << " median=" << median
              << " mean=" << (sum / static_cast<double>(values.size()))
              << " max=" << values.back() << '\n';
}

void usage() {
    std::cerr << "usage: loopfinder_bench <audio_file> [--warmup=N] [--iterations=N]"
                 " [--pcm] [--top=N] [--grid=N] [--hpss] [--no-refine]"
                 " [--no-duration-priority]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }

    const std::string filepath = argv[1];
    int warmup = 1;
    int iterations = 5;
    bool pcmMode = false;
    loopfinder::LoopFinder::Config config;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto parseOption = [&](const char* name, int& target) {
            const std::string prefix = std::string(name) + "=";
            return arg.rfind(prefix, 0) == 0 &&
                   parseNonNegative(arg.substr(prefix.size()), target);
        };

        if (parseOption("--warmup", warmup) || parseOption("--iterations", iterations) ||
            parseOption("--top", config.topN) ||
            parseOption("--grid", config.candidateFrameStep)) {
            continue;
        }
        if (arg == "--pcm") pcmMode = true;
        else if (arg == "--hpss") config.useHPSS = true;
        else if (arg == "--no-refine") config.enableTransitionRefine = false;
        else if (arg == "--no-duration-priority") config.prioritizeDuration = false;
        else {
            std::cerr << "unknown or invalid option: " << arg << '\n';
            usage();
            return 1;
        }
    }
    if (iterations <= 0 || config.topN <= 0) {
        std::cerr << "iterations and top must be greater than zero\n";
        return 1;
    }

    std::vector<double> decodeTimes;
    std::vector<double> analyzeTimes;
    decodeTimes.reserve(static_cast<size_t>(iterations));
    analyzeTimes.reserve(static_cast<size_t>(iterations));
    std::vector<loopfinder::LoopPoint> reference;
    bool haveReference = false;
    bool consistent = true;
    loopfinder::PCMData metadata;

    if (pcmMode) {
        loopfinder::AudioDecoder decoder;
        if (!decoder.decode(filepath.c_str(), metadata)) {
            std::cerr << "decode failed: " << filepath << '\n';
            return 1;
        }
        // Keep only raw interleaved PCM, simulating Android findLoopPoints(pcm, ...)
        metadata.samples.clear();
        metadata.samples.shrink_to_fit();

        for (int run = 0; run < warmup + iterations; ++run) {
            RunResult current;
            const auto analyzeStart = Clock::now();
            current.points = loopfinder::LoopFinder().analyzePCM(
                metadata.playbackSamples.data(), metadata.totalSamples,
                metadata.sampleRate, metadata.numChannels, config);
            const auto analyzeEnd = Clock::now();
            current.analyzeMs = elapsedMs(analyzeStart, analyzeEnd);

            if (run >= warmup) {
                analyzeTimes.push_back(current.analyzeMs);
                if (!haveReference) {
                    reference = current.points;
                    haveReference = true;
                } else if (!sameResults(reference, current.points)) {
                    consistent = false;
                }
                std::cout << "run " << (run - warmup + 1)
                          << ": analyzePCM=" << current.analyzeMs
                          << " ms, loops=" << current.points.size() << '\n';
            }
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "audio: " << filepath << " (mode=pcm)\n"
                  << "format: sampleRate=" << metadata.sampleRate
                  << ", channels=" << metadata.numChannels
                  << ", frames=" << metadata.totalSamples
                  << ", warmup=" << warmup
                  << ", iterations=" << iterations << '\n';
        printStats("analyzePCM", analyzeTimes);
        std::cout << "result consistency (exact, same process): "
                  << (consistent ? "PASS" : "FAIL") << '\n';
        return consistent ? 0 : 2;
    }

    for (int run = 0; run < warmup + iterations; ++run) {
        RunResult current;
        loopfinder::AudioDecoder decoder;
        const auto decodeStart = Clock::now();
        const bool decoded = decoder.decode(filepath.c_str(), metadata);
        const auto decodeEnd = Clock::now();
        if (!decoded) {
            std::cerr << "decode failed: " << filepath << '\n';
            return 1;
        }

        current.decodeMs = elapsedMs(decodeStart, decodeEnd);
        const auto analyzeStart = Clock::now();
        current.points = loopfinder::LoopFinder().analyze(metadata, config);
        const auto analyzeEnd = Clock::now();
        current.analyzeMs = elapsedMs(analyzeStart, analyzeEnd);

        if (run >= warmup) {
            decodeTimes.push_back(current.decodeMs);
            analyzeTimes.push_back(current.analyzeMs);
            if (!haveReference) {
                reference = current.points;
                haveReference = true;
            } else if (!sameResults(reference, current.points)) {
                consistent = false;
            }
            std::cout << "run " << (run - warmup + 1)
                      << ": decode=" << current.decodeMs
                      << " ms, analyze=" << current.analyzeMs
                      << " ms, loops=" << current.points.size() << '\n';
        }
    }

    std::cout << std::fixed << std::setprecision(3)
              << "audio: " << filepath << '\n'
              << "format: sampleRate=" << metadata.sampleRate
              << ", channels=" << metadata.numChannels
              << ", frames=" << metadata.totalSamples
              << ", warmup=" << warmup
              << ", iterations=" << iterations << '\n';
    printStats("decode", decodeTimes);
    printStats("analyze", analyzeTimes);
    std::cout << "result consistency (exact, same process): "
              << (consistent ? "PASS" : "FAIL") << '\n';
    return consistent ? 0 : 2;
}
