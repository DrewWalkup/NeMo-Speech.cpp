// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <random>

namespace nemo_speech::s2s {

struct TextSamplingConfig {
    float temperature;
    float top_p;
    float repetition_penalty;
    uint32_t seed = std::random_device{}();
};

// One instance per stream. Text draws never consume the tool or acoustic RNG.
class TextSampler {
   public:
    explicit TextSampler(TextSamplingConfig config) : config_(config), rng_(config.seed) {}

    const TextSamplingConfig& config() const { return config_; }
    int sample(
        const float* logits, int vocab_size, const int64_t* history, int steps, int pad, int bos,
        int eos);

   private:
    TextSamplingConfig config_;
    std::mt19937_64 rng_;
};

}  // namespace nemo_speech::s2s
