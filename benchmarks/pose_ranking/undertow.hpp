// Undertow. Reuse Leeway's fitted contact forces for search. The native
// grid consumes a sampled potential. All values are deterministic functions
// of the same six radial curves and eleven channels that drive correction.
#pragma once
#include "pair_field.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace dock::undertow {

struct Curve {
    double offset, width;
    std::array<double, 11> weight;
};
using Field = std::array<Curve, 6>;

inline Field load(const std::filesystem::path& file) {
    if (std::filesystem::file_size(file) > 8192)
        throw std::runtime_error("oversized field");
    std::ifstream input(file);
    std::string version;
    if (!(input >> version) || version != "UNDERTOW1")
        throw std::runtime_error("expected UNDERTOW1");
    Field result{};
    for (auto& row : result) {
        if (!(input >> row.offset >> row.width) || !std::isfinite(row.offset) ||
            !std::isfinite(row.width) || std::abs(row.offset) > 8.0 || row.width <= 0.0 || row.width > 4.0)
            throw std::runtime_error("invalid radial curve");
        for (auto& w : row.weight) {
            if (!(input >> w) || !std::isfinite(w) || std::abs(w) > 1.0e5)
                throw std::runtime_error("invalid contact force");
        }
    }
    input >> std::ws;
    if (!input.eof()) throw std::runtime_error("trailing contact force data");
    return result;
}

inline void integrate(const Field& f, Type l, Type p, ReceptorRole role, float* out) {
    const auto a = chemistry(l), b = chemistry(p);
    const auto donor = a.donor && b.acceptor, acceptor = a.acceptor && b.donor;
    const auto pl = a.donor || a.acceptor, pr = b.donor || b.acceptor;
    const auto ring = role == ReceptorRole::aromatic_carbon;
    // The grid does not distinguish aromatic from aliphatic ligand carbon.
    // Omit its pi terms rather than reward every carbon. The angular map
    // uses the mean unknown ligand-axis factor and the receptor polar axis.
    std::array<double, 6> radial{}, polar{};
    for (unsigned j = 0; j < f.size(); ++j) {
        const auto& w = f[j].weight;
        radial[j] = w[0] + w[1] * (a.hydrophobic && b.hydrophobic)
            + w[3] * donor + w[4] * acceptor + w[5] * (pl && pr && !donor && !acceptor)
            + w[6] * a.charge * b.charge + w[7] * (p == Type::metal && pl)
            + w[9] * (a.charge > 0 && ring) + w[10] * (pl != pr);
        polar[j] = w[8] * (donor || acceptor) * 0.5;
    }
    // With unit vector pointing from the ligand toward the receptor,
    // F(r) = dU/dr. Integrate inward using midpoint quadrature, U(7)=0.
    double base = 0.0, aligned = 0.0;
    constexpr double step = 0.05;
    constexpr double limit = pair_field::coefficient_limit;
    static_assert(pair_field::knot_count == 13 && pair_field::minimum_distance == 2.0f &&
                  pair_field::cutoff == 7.0f);
    for (int tick = 99; tick >= 0; --tick) {
        const double d = 2.0 + (tick + 0.5) * step;
        const double edge = std::min(1.0, 7.0 - d);
        const double taper = step * edge * edge * (3 - 2 * edge);
        for (unsigned j = 0; j < f.size(); ++j) {
            const double x = (d - (a.radius + b.radius) - f[j].offset) / f[j].width;
            const double da = taper * std::exp(-0.5 * x * x);
            base -= da * radial[j];
            aligned -= da * polar[j];
        }
        if (tick % 8 == 0) {
            const auto k = static_cast<unsigned>(tick / 8);
            out[k] = static_cast<float>(limit * std::tanh(base / limit));
            out[pair_field::knot_count + k] = static_cast<float>(limit * std::tanh(aligned / limit));
        }
    }
}

inline std::vector<float> table(const std::filesystem::path& file) {
    const auto f = load(file);
    std::vector<float> out(pair_field::width);
    for (unsigned i = 1; i < type_count; ++i) {
        for (unsigned j = 1; j < type_count; ++j) {
            const auto a = static_cast<Type>(i), b = static_cast<Type>(j);
            for (unsigned r = 0; r < pair_field::role_count; ++r) {
                const auto role = static_cast<ReceptorRole>(r);
                integrate(f, a, b, role, out.data() + pair_field::index(a, b, role, 0));
            }
        }
    }
    return out;
}

} // namespace dock::undertow
