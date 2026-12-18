#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <vector>

namespace dock::coverage {

// Use the original candidate order for ties. The candidate set is fixed by the
// first pass, even when optional local evidence changes the scores within it.
inline std::vector<unsigned> select(std::span<const unsigned> best,
                                    std::span<const float> evidence,
                                    std::span<const float> preference, unsigned modes,
                                    const auto& squared_distance) {
    const auto n = static_cast<unsigned>(evidence.size());
    const auto k = static_cast<unsigned>(best.size());
    const auto count = std::min(n, modes);
    const double peak = *std::max_element(evidence.begin(), evidence.end());
    const double top = *std::max_element(preference.begin(), preference.end());
    std::vector<double> residual(k), favor(k), kernel(k * k);
    std::vector<bool> available(k, true);
    constexpr double width = 1.32, radius = 1.45;
    const double threshold = std::exp(-.5 * radius * radius / (width * width));
    for (unsigned i = 0; i < k; ++i) {
        const auto a = best[i];
        double density = 0;
        for (unsigned j = 0; j < k; ++j) {
            const double d2 = squared_distance(a, best[j]);
            kernel[i * k + j] = std::exp(-.5 * d2 / (width * width));
            density += std::exp(-.5 * d2 / (.75 * .75));
        }
        const double relative = evidence[a] - peak;
        residual[i] = std::exp(std::max(-40., 1.25 * relative)) / std::pow(density, .55);
        favor[i] = std::exp(.28 * relative + .3 * (preference[a] - top));
    }
    std::vector<unsigned> result;
    while (result.size() < count) {
        double maximum = -1;
        unsigned pick = k;
        for (unsigned i = 0; i < k; ++i) {
            if (!available[i]) continue;
            const auto row = kernel.data() + i * k;
            const auto gain = favor[i] * std::inner_product(row, row + k, residual.begin(), 0.);
            if (gain > maximum) {
                maximum = gain;
                pick = i;
            }
        }
        if (pick == k) break;
        result.push_back(best[pick]);
        for (unsigned j = 0; j < k; ++j) {
            const auto overlap = kernel[pick * k + j];
            residual[j] *= 1 - overlap;
            if (overlap > threshold) available[j] = false;
        }
    }
    // A narrow pocket may contain fewer distinct minima than requested.
    if (result.size() < count) {
        std::vector<unsigned> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return evidence[a] > evidence[b]; });
        std::vector<bool> retained(n);
        for (auto i : result) retained[i] = true;
        for (auto i : order) {
            if (result.size() == count) break;
            if (!retained[i]) result.push_back(i);
        }
    }
    return result;
}

} // namespace dock::coverage
