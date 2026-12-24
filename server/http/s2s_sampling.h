// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

#include "json.h"
#include "s2s/llm/sampling.h"

namespace nemo_speech::http {

// Parse into a copy: a failed update must not partially change a live stream.
inline s2s::TextSamplingConfig
resolve_sampling(const json::Value& value, s2s::TextSamplingConfig config) {
    if (!value.is_object())
        throw std::invalid_argument("session.sampling must be an object");
    for (const auto& [key, field] : value.object()) {
        if (!field.is_number() || !std::isfinite(field.number()))
            throw std::invalid_argument("session.sampling." + key + " must be a finite number");
        const double n = field.number();
        if (key == "temperature") {
            if (n < 0 || n > 5 || (n > 0 && n < 0.001))
                throw std::invalid_argument("temperature must be 0 or in [0.001, 5]");
            config.temperature = static_cast<float>(n);
        } else if (key == "top_p") {
            if (n <= 0 || n > 1 || static_cast<float>(n) == 0)
                throw std::invalid_argument("top_p must be in (0, 1]");
            config.top_p = static_cast<float>(n);
        } else if (key == "repetition_penalty") {
            if (n < 0.01f || n > 10)
                throw std::invalid_argument("repetition_penalty must be in [0.01, 10]");
            config.repetition_penalty = static_cast<float>(n);
        } else if (key == "seed") {
            if (n < 0 || n > std::numeric_limits<uint32_t>::max() || n != std::trunc(n))
                throw std::invalid_argument("seed must be an unsigned 32-bit integer");
            config.seed = static_cast<uint32_t>(n);
        } else {
            throw std::invalid_argument("Unknown session.sampling field: " + key);
        }
    }
    return config;
}

inline json::Value
sampling_json(const s2s::TextSamplingConfig& config) {
    return json::Value::Object{
        {"temperature", config.temperature},
        {"top_p", config.top_p},
        {"repetition_penalty", config.repetition_penalty},
        {"seed", static_cast<double>(config.seed)},
    };
}

}  // namespace nemo_speech::http
