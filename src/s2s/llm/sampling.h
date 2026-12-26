// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <random>

struct llama_vocab;

namespace nemo_speech::s2s {

struct TextSamplingConfig {
    float temperature;
    float top_p;
    float repetition_penalty;
    uint32_t seed = std::random_device{}();
    bool enhanced = false;
    int repeat_last_n = 128;
    int top_k = 0;
    float min_p = 0;
    float dry_multiplier = 0;
    bool loop_guard = false;
};

// One instance per stream. Text draws never consume the tool or acoustic RNG.
class TextSampler {
   public:
    explicit TextSampler(TextSamplingConfig config);
    ~TextSampler();
    void reset(TextSamplingConfig config);
    void accept(int token, int pad, int bos, int eos);
    bool repeating() const;

    const TextSamplingConfig& config() const { return config_; }
    int sample(
        const float* logits, int vocab_size, const int64_t* history, int steps, int pad, int bos,
        int eos, const llama_vocab* vocab = nullptr);

   private:
    struct Enhanced;
    std::unique_ptr<Enhanced> enhanced_;
    TextSamplingConfig config_;
    std::mt19937_64 rng_;
};

}  // namespace nemo_speech::s2s
