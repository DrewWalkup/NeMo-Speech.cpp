// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone CPU checks: no CUDA, model weights or running server required.
#include <iostream>
#include <stdexcept>
#include <string>

#include "s2s_sampling.h"

using nemo_speech::http::resolve_sampling;
using nemo_speech::http::sampling_json;
using nemo_speech::json::Value;
using nemo_speech::s2s::TextSampler;
using nemo_speech::s2s::TextSamplingConfig;

static void
check(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

static void
check_updates() {
    const TextSamplingConfig defaults{0.0f, 1.0f, 1.0f, 123};
    const auto first = resolve_sampling(Value::parse(R"({"temperature":0.6,"seed":0})"), defaults);
    const auto second = resolve_sampling(
        Value::parse(R"({"top_p":0.95,"repetition_penalty":1.05,"seed":4294967295})"), first);
    check(first.seed == 0 && first.top_p == 1 && defaults.seed == 123, "isolated defaults");
    check(
        second.temperature == 0.6f && second.top_p == 0.95f && second.repetition_penalty == 1.05f,
        "partial update dropped settings");
    const auto effective = Value::parse(sampling_json(second).dump());
    check(effective.at("seed").number() == 4294967295.0, "seed truncated");
    check(
        sampling_json(resolve_sampling(effective, defaults)).dump() == effective.dump(),
        "settings do not round-trip");
    for (const char* invalid :
         {"null", "[]", R"({"seed":true})", R"({"seed":-1})", R"({"seed":1.5})",
          R"({"seed":4294967296})", R"({"temperature":-1})", R"({"temperature":6})",
          R"({"temperature":"0.5"})", R"({"top_p":0})", R"({"top_p":1.1})",
          R"({"repetition_penalty":0})", R"({"temperature":0.5,"min_p":0.1})"}) {
        try {
            resolve_sampling(Value::parse(invalid), defaults);
            throw std::runtime_error(std::string("accepted ") + invalid);
        }
        catch (const std::invalid_argument&) {
        }
    }
}

static void
check_sampling() {
    // Tiny vocabulary: padding, beginning, end, and two ordinary tokens.
    const float logits[] = {-100, -100, -100, 1.0f, 0.9f};
    const int64_t history[] = {0, 1, 2, 3};
    for (float temperature : {0.0f, 1.0f}) {
        TextSampler reference({temperature, 1, 1, 0});
        for (int i = 0; i < 32; ++i)
            check(reference.sample(logits, 5, history, 4, 0, 1, 2) == 3, "greedy regression");
    }
    TextSampler penalized({0, 1, 1.5f, 42});
    check(penalized.sample(logits, 5, history, 4, 0, 1, 2) == 4, "penalty ignored");
    TextSampler first({0.6f, 0.95f, 1, 0});
    TextSampler replay({0.6f, 0.95f, 1, 0});
    TextSampler other({0.6f, 0.95f, 1, 17});
    bool differs = false;
    for (int i = 0; i < 96; ++i) {
        float special[] = {0, 0, 0, 0, 0};
        special[i % 3] = 0.1f;
        check(first.sample(special, 5, history, 4, 0, 1, 2) == i % 3, "control token changed");
        const int token = first.sample(logits, 5, history, 4, 0, 1, 2);
        const int different_seed = other.sample(logits, 5, history, 4, 0, 1, 2);
        differs |= token != different_seed;
        check(token == replay.sample(logits, 5, history, 4, 0, 1, 2), "stream RNG leaked");
    }
    check(differs, "seed ignored or sampling always greedy");
}

int
main() {
    check_updates();
    check_sampling();
    std::cout << "VoiceChat text sampling checks passed\n";
}
