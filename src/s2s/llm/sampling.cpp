// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace nemo_speech::s2s {

// VoiceChat reference decoding, including the temperature=1 greedy shortcut.
int
TextSampler::sample(
    const float* logits, int V, const int64_t* history, int steps, int pad, int bos, int eos) {
    const int greedy = static_cast<int>(std::max_element(logits, logits + V) - logits);
    const bool fast = config_.top_p >= 1.0f && config_.repetition_penalty == 1.0f &&
                      (config_.temperature == 0.0f || config_.temperature == 1.0f);
    if (fast || greedy == pad || greedy == bos || greedy == eos)
        return greedy;

    std::vector<float> l(logits, logits + V);
    if (config_.repetition_penalty != 1.0f && steps > 0) {
        std::vector<bool> seen(V, false);
        for (int t = 0; t < steps; t++) {
            const int id = static_cast<int>(history[t]);
            if (id == pad || id == bos || id == eos)
                continue;
            if (id >= 0 && id < V)
                seen[id] = true;
        }
        for (int i = 0; i < V; i++) {
            if (!seen[i])
                continue;
            l[i] = l[i] > 0 ? l[i] / config_.repetition_penalty : l[i] * config_.repetition_penalty;
        }
    }
    if (config_.temperature == 0.0f)
        return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
    if (config_.temperature != 1.0f)
        for (auto& v : l) v /= config_.temperature;

    std::vector<int> order(V);
    for (int i = 0; i < V; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return l[a] > l[b]; });
    float mx = l[order[0]];
    double denom = 0;
    std::vector<double> p(V);
    for (int i = 0; i < V; i++) {
        p[i] = std::exp(static_cast<double>(l[order[i]]) - mx);
        denom += p[i];
    }
    double cum = 0;
    int keep = V;
    for (int i = 0; i < V; i++) {
        cum += p[i] / denom;
        if (cum > config_.top_p) {
            keep = i + 1;
            break;
        }
    }
    double sub = 0;
    for (int i = 0; i < keep; i++) sub += p[i];
    double r = std::uniform_real_distribution<double>(0.0, sub)(rng_);
    for (int i = 0; i < keep; i++) {
        r -= p[i];
        if (r <= 0)
            return order[i];
    }
    return order[0];
}

}  // namespace nemo_speech::s2s
