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
    if (const auto* mode = value.find("mode")) {
        if (!mode->is_string() || (mode->string() != "enhanced" && mode->string() != "reference"))
            throw std::invalid_argument("sampling.mode must be reference or enhanced");
        if (mode->string() == "reference")
            config = {config.temperature, config.top_p, config.repetition_penalty, config.seed};
        else
            config.enhanced = true;
    }
    for (const auto& [key, field] : value.object()) {
        if (key == "mode")
            continue;
        if (config.enhanced && key == "loop_guard") {
            if (!field.is_bool())
                throw std::invalid_argument("loop_guard must be a boolean");
            config.loop_guard = field.boolean();
            continue;
        }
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
        } else if (config.enhanced && (key == "repeat_last_n" || key == "top_k")) {
            if (n < 0 || n > 4096 || n != std::trunc(n))
                throw std::invalid_argument(key + " must be an integer in [0, 4096]");
            (key == "top_k" ? config.top_k : config.repeat_last_n) = static_cast<int>(n);
        } else if (config.enhanced && key == "min_p") {
            if (n < 0 || n > 1 || (n > 0 && static_cast<float>(n) == 0))
                throw std::invalid_argument("min_p must be in [0, 1]");
            config.min_p = static_cast<float>(n);
        } else if (config.enhanced && key == "dry_multiplier") {
            if (n < 0 || n > 10 || (n > 0 && static_cast<float>(n) == 0))
                throw std::invalid_argument("dry_multiplier must be in [0, 10]");
            config.dry_multiplier = static_cast<float>(n);
        } else {
            throw std::invalid_argument("Unsupported session.sampling field for this mode: " + key);
        }
    }
    return config;
}

inline json::Value
sampling_json(const s2s::TextSamplingConfig& config) {
    json::Value result = json::Value::Object{
        {"temperature", config.temperature},
        {"top_p", config.top_p},
        {"repetition_penalty", config.repetition_penalty},
        {"seed", static_cast<double>(config.seed)},
    };
    if (config.enhanced) {
        result["mode"] = "enhanced";
        result["repeat_last_n"] = config.repeat_last_n;
        result["top_k"] = config.top_k;
        result["min_p"] = config.min_p;
        result["dry_multiplier"] = config.dry_multiplier;
        result["loop_guard"] = config.loop_guard;
    }
    return result;
}

}  // namespace nemo_speech::http
