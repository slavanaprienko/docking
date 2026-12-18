#pragma once

#include "dock.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>

namespace dock::detail {

struct GuideFit {
    Quaternion rotation;
    Vec translation;
};

// Least-squares proper rigid fit, target = rotation(source) + translation.
// Three non-collinear points suffice. Planar mappings are valid.
inline std::optional<GuideFit> fit_guide(std::span<const std::array<double, 3>> source,
                                         std::span<const std::array<double, 3>> target) {
    if (source.size() != target.size() || source.size() < 3) return std::nullopt;
    constexpr double limit = std::numeric_limits<float>::max();
    std::array<double, 3> from{}, to{};
    for (std::size_t n = 0; n < source.size(); ++n) {
        for (int i = 0; i < 3; ++i) {
            if (!(std::abs(source[n][i]) <= limit && std::abs(target[n][i]) <= limit))
                return std::nullopt;
            from[i] += source[n][i];
            to[i] += target[n][i];
        }
    }
    for (int i = 0; i < 3; ++i) {
        from[i] /= source.size();
        to[i] /= source.size();
    }

    double h[3][3]{}, source_norm = 0, target_norm = 0;
    for (std::size_t n = 0; n < source.size(); ++n) {
        for (int i = 0; i < 3; ++i) {
            const double x = source[n][i] - from[i], y = target[n][i] - to[i];
            source_norm += x * x;
            target_norm += y * y;
            for (int j = 0; j < 3; ++j) h[i][j] += x * (target[n][j] - to[j]);
        }
    }
    const double scale = std::sqrt(source_norm) * std::sqrt(target_norm);
    if (!(scale > 0)) return std::nullopt;

    // Horn's symmetric quaternion matrix, ordered (w, x, y, z).
    // Scale by the point norms so the tolerances below are dimensionless.
    double a[4][4]{}, v[4][4]{};
    const double trace = h[0][0] + h[1][1] + h[2][2];
    a[0][0] = trace / scale;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        a[0][i + 1] = a[i + 1][0] = (h[j][k] - h[k][j]) / scale;
        a[i + 1][i + 1] = (2 * h[i][i] - trace) / scale;
        a[i + 1][j + 1] = a[j + 1][i + 1] = (h[i][j] + h[j][i]) / scale;
    }
    for (int i = 0; i < 4; ++i) v[i][i] = 1;

    // Cyclic Jacobi diagonalization. The optimal quaternion belongs to
    // the largest algebraic eigenvalue, even for reflected point sets.
    constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
    for (int sweep = 0; ; ++sweep) {
        bool changed = false;
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                const double off = a[p][q];
                if (std::abs(off) <= tolerance) continue;
                changed = true;
                const double delta = (a[q][q] - a[p][p]) * 0.5;
                const double t = off / (delta + std::copysign(std::hypot(delta, off), delta));
                const double c = 1 / std::sqrt(1 + t * t), s = t * c;
                const auto rotate = [&](double& x, double& y) {
                    const double old = x;
                    x = c * old - s * y;
                    y = s * old + c * y;
                };
                a[p][p] -= t * off;
                a[q][q] += t * off;
                a[p][q] = a[q][p] = 0;
                for (int i = 0; i < 4; ++i) {
                    rotate(v[i][p], v[i][q]);
                    if (i == p || i == q) continue;
                    rotate(a[i][p], a[i][q]);
                    a[p][i] = a[i][p];
                    a[q][i] = a[i][q];
                }
            }
        }
        if (!changed) break;
        if (sweep == 23) return std::nullopt;
    }
    int best = 0;
    for (int i = 1; i < 4; ++i) if (a[i][i] > a[best][best]) best = i;
    // A repeated leading eigenvalue leaves the rotation underdetermined.
    for (int i = 0; i < 4; ++i)
        if (i != best && !(a[best][best] - a[i][i] > 1e-12)) return std::nullopt;

    double q[4]{}, norm = 0;
    for (int i = 0; i < 4; ++i) norm += v[i][best] * v[i][best];
    if (!(norm > 0)) return std::nullopt;
    const double factor = std::copysign(1 / std::sqrt(norm), v[0][best]);
    for (int i = 0; i < 4; ++i) q[i] = v[i][best] * factor;
    // Compute the translation in double precision before converting the fit.
    double twice[3], shift[3];
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        twice[i] = 2 * (q[j + 1] * from[k] - q[k + 1] * from[j]);
    }
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        shift[i] = to[i] - (from[i] + q[0] * twice[i] + q[j + 1] * twice[k] - q[k + 1] * twice[j]);
        if (!(std::abs(shift[i]) <= limit)) return std::nullopt;
    }
    const Quaternion rotation{float(q[0]), {float(q[1]), float(q[2]), float(q[3])}};
    return GuideFit{rotation.normalized(), {float(shift[0]), float(shift[1]), float(shift[2])}};
}

} // namespace dock::detail
