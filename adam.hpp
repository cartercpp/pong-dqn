//
// Created by cartercpp on 12/20/26.
//

#pragma once

#include <vector>
#include <cmath>
#include <cstddef>

// Per-parameter-tensor Adam state. Zero-initialised lazily on the first update.
struct adam_state
{
    std::vector<float> m, v;
    long t = 0;
};

// One Adam step. Consumes (and zeroes) the accumulated gradient g, matching what the old SGD update did.
inline void adam_update(std::vector<float>& w, std::vector<float>& g, adam_state& s, float learningRate)
{
    constexpr float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1e-8f;

    if (s.m.size() != w.size())
    {
        s.m.assign(w.size(), 0.0f);
        s.v.assign(w.size(), 0.0f);
        s.t = 0;
    }

    ++s.t;
    const float correction1 = 1.0f - std::pow(beta1, static_cast<float>(s.t)),
                correction2 = 1.0f - std::pow(beta2, static_cast<float>(s.t));

    for (std::size_t i = 0; i < w.size(); ++i)
    {
        s.m[i] = beta1 * s.m[i] + (1.0f - beta1) * g[i];
        s.v[i] = beta2 * s.v[i] + (1.0f - beta2) * g[i] * g[i];
        w[i] -= learningRate * (s.m[i] / correction1) / (std::sqrt(s.v[i] / correction2) + epsilon);
        g[i] = 0.0f;
    }
}