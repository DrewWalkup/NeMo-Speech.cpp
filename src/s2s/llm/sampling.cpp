// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <vector>

#include "llama.h"

namespace nemo_speech::s2s {

// Only the opt-in path allocates candidates or llama.cpp state. The vocabulary
// is shared, but the chain and its mutable history belong to exactly one stream.
struct TextSampler::Enhanced {
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> chain{
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free};
    llama_sampler* dry = nullptr;  // owned by chain
    std::vector<llama_token_data> candidates;
    std::deque<int> recent;
    bool repeating = false;

    // Exact tandem repeats only. Three copies of a long phrase are enough;
    // short fragments require more evidence. Never count PADs as words.
    void observe(int token) {
        constexpr int max_period = 32;
        constexpr int min_tokens = 18;
        if (recent.size() == 3 * max_period)
            recent.pop_front();
        recent.push_back(token);
        const int n = static_cast<int>(recent.size());
        if (n < min_tokens)
            return;
        for (int period = 1; period <= n / 3; ++period) {
            if (recent[n - 1 - period] != token)
                continue;
            const int copies = std::max(3, (min_tokens + period - 1) / period);
            const int span = period * copies;
            if (span <= n &&
                std::equal(
                    recent.end() - span, recent.end() - period, recent.end() - span + period)) {
                repeating = true;
                return;
            }
        }
    }

    Enhanced(const TextSamplingConfig& cfg, int size, const llama_vocab* vocab) {
        candidates.reserve(size);
        auto add = [&](llama_sampler* sampler) { llama_sampler_chain_add(chain.get(), sampler); };
        if (cfg.repetition_penalty != 1 && cfg.repeat_last_n > 0)
            add(llama_sampler_init_penalties(
                size, cfg.repeat_last_n, cfg.repetition_penalty, 0, 0));
        if (cfg.dry_multiplier > 0) {
            if (!vocab)
                throw std::invalid_argument("DRY requires the loaded VoiceChat vocabulary");
            // Native BOS/EOS delimit spoken replies, not punctuation or PAD frames.
            dry = llama_sampler_init_dry(vocab, cfg.dry_multiplier, 1.75f, 2, 256, nullptr, 0);
            add(dry);
        }
        if (cfg.temperature == 0) {
            add(llama_sampler_init_greedy());
            return;
        }
        if (cfg.temperature != 1)
            add(llama_sampler_init_temp(cfg.temperature));
        if (cfg.top_k > 0)
            add(llama_sampler_init_top_k(cfg.top_k));
        if (cfg.top_p < 1)
            add(llama_sampler_init_top_p(cfg.top_p, 1));
        if (cfg.min_p > 0)
            add(llama_sampler_init_min_p(cfg.min_p, 1));
    }

    int draw(const float* logits, int size, int pad, int bos, int eos, std::mt19937_64& rng) {
        candidates.clear();
        for (int i = 0; i < size; ++i) {
            if (i != pad && i != bos && i != eos)
                candidates.push_back({i, logits[i], 0});
        }
        llama_token_data_array data{candidates.data(), candidates.size(), -1, false};
        llama_sampler_apply(chain.get(), &data);
        if (data.selected >= 0)
            return data.data[data.selected].id;

        // Use the stream RNG for the final draw. llama_sampler_init_dist treats
        // UINT32_MAX as a random seed, but our wire protocol promises all 32 bits.
        const auto* end = data.data + data.size;
        const auto* best = std::max_element(
            data.data, data.data + data.size, [](auto a, auto b) { return a.logit < b.logit; });
        double total = 0;
        for (auto* p = data.data; p != end; ++p) {
            p->p = std::exp(p->logit - best->logit);
            total += p->p;
        }
        double r = std::uniform_real_distribution<double>(0, total)(rng);
        for (auto* p = data.data; p != end; ++p) {
            r -= p->p;
            if (r < 0)
                return p->id;
        }
        return best->id;
    }
};

TextSampler::TextSampler(TextSamplingConfig config) : config_(config), rng_(config.seed) {}
TextSampler::~TextSampler() = default;

void
TextSampler::reset(TextSamplingConfig config) {
    enhanced_.reset();
    config_ = config;
    rng_.seed(config.seed);
}

bool
TextSampler::repeating() const {
    return enhanced_ && enhanced_->repeating;
}

void
TextSampler::accept(int token, int pad, int bos, int eos) {
    if (!enhanced_ || token == pad)
        return;
    if (token == bos || token == eos) {
        enhanced_->recent.clear();
        enhanced_->repeating = false;
        if (enhanced_->dry)
            llama_sampler_reset(enhanced_->dry);
        return;
    }
    if (config_.loop_guard)
        enhanced_->observe(token);
    llama_sampler_accept(enhanced_->chain.get(), token);
}

// VoiceChat reference decoding, including the temperature=1 greedy shortcut.
int
TextSampler::sample(
    const float* logits, int V, const int64_t* history, int steps, int pad, int bos, int eos,
    const llama_vocab* vocab) {
    const int greedy = static_cast<int>(std::max_element(logits, logits + V) - logits);
    if (config_.enhanced) {
        if (!enhanced_)
            enhanced_ = std::make_unique<Enhanced>(config_, V, vocab);
        // Preserve native timing decisions; stochastic draws cannot invent controls.
        if (greedy == pad || greedy == bos || greedy == eos)
            return greedy;
        return enhanced_->draw(logits, V, pad, bos, eos, rng_);
    }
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
