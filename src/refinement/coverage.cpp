// Replay diversity selection on a fixed subset of at most 128 + 248 placements.
#include "dock.hpp"
#include "pose_coverage.hpp"

#include "rigid_api.hpp"

FD_RIGID_API int fixed_dock_rigid_cover(unsigned n, unsigned atoms, unsigned arms, const float* coordinates,
                        const float* evidence, const float* preference, unsigned* out) noexcept {
    if (n < 24 || n > 376 || !atoms || atoms > 2048 || !arms || arms > 8 ||
        !coordinates || !evidence || !preference || !out) return 1;
    try {
        std::vector<dock::Vec> xyz(n * atoms);
        for (unsigned i = 0; i < xyz.size(); ++i) {
            const auto p = coordinates + i * 3;
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return 1;
            xyz[i] = {p[0], p[1], p[2]};
        }
        std::vector<unsigned> indices(n);
        std::iota(indices.begin(), indices.end(), 0u);
        std::vector<double> distances(n * n);
        for (unsigned i = 0; i < n; ++i) {
            for (unsigned j = 0; j < i; ++j) {
                double sum = 0;
                for (unsigned k = 0; k < atoms; ++k) {
                    const auto d = xyz[i * atoms + k] - xyz[j * atoms + k];
                    sum += dot(d, d);
                }
                if (!std::isfinite(sum)) return 1;
                distances[i*n + j] = distances[j*n + i] = sum / atoms;
            }
        }
        for (unsigned a = 0; a < arms; ++a, evidence += n, preference += n, out += 24) {
            for (unsigned j = 0; j < n; ++j)
                if (!std::isfinite(evidence[j]) || !std::isfinite(preference[j])) return 1;
            const auto chosen = dock::coverage::select(indices, {evidence, n}, {preference, n}, 24,
                        [&](unsigned i, unsigned j) { return distances[i*n + j]; });
            if (chosen.size() != 24) return 2;
            std::copy(chosen.begin(), chosen.end(), out);
        }
        return 0;
    } catch (...) {
        return 3;
    }
}
