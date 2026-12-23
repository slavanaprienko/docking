#pragma once

#include "dock.hpp"

#include <fstream>
#include <stdexcept>

namespace dock::pair_field {

inline constexpr unsigned role_count = 3;
inline constexpr unsigned channel_count = 2;
inline constexpr unsigned knot_count = 13;
inline constexpr unsigned width = type_count * type_count * role_count * channel_count * knot_count;
inline constexpr float minimum_distance = 2.0f;
inline constexpr float cutoff = 7.0f;
inline constexpr float coefficient_limit = 2.0f;
inline constexpr float strength_limit = 8.0f;
static_assert(type_count == 33 && static_cast<unsigned>(ReceptorRole::aromatic_carbon) == role_count - 1);

// FDPAIR1 stores dense rows in this order, with the radial knot varying fastest.
// The type and role indices are their native enum values. Channel 0 is radial;
// channel 1 is radial times the receptor hydrogen-bond alignment factor.
inline constexpr unsigned index(Type ligand, Type receptor, ReceptorRole role,
                                unsigned channel, unsigned knot = 0) {
    return ((((type_index(ligand) * type_count + type_index(receptor)) * role_count
              + static_cast<unsigned>(role)) * channel_count + channel) * knot_count + knot);
}

struct RadialBasis {
    unsigned first;
    float first_weight, next_weight;
};

// Linear hats at 2.0, 2.4, ..., 6.8 A, followed by a linear taper to zero at 7 A.
inline RadialBasis radial(float distance) {
    if (distance < minimum_distance || distance >= cutoff) return {};
    const float offset = (distance - minimum_distance) * 2.5f;
    const auto first = static_cast<unsigned>(offset);
    if (first >= knot_count - 1)
        return {knot_count - 1, std::clamp((cutoff - distance) / 0.2f, 0.0f, 1.0f), 0.0f};
    const float fraction = offset - first;
    return {first, 1.0f - fraction, fraction};
}

inline bool complementary(Type ligand, Type receptor) {
    const auto a = chemistry(ligand), b = chemistry(receptor);
    return (a.donor && b.acceptor) || (a.acceptor && b.donor);
}

// The same receptor-axis alignment used by Grid's native H-bond term.
inline float alignment(Vec axis, Vec displacement, float distance) {
    if (dot(axis, axis) <= 0.5f) return 1.0f;
    const float cosine = dot(axis, displacement) / distance;
    const float a = std::clamp((cosine + 0.20f) / 0.90f, 0.0f, 1.0f);
    return 0.25f + 0.75f * a * a * (3.0f - 2.0f * a);
}

inline float evaluate(const float* coefficients, RadialBasis basis) {
    float value = coefficients[basis.first] * basis.first_weight;
    if (basis.next_weight != 0) value += coefficients[basis.first + 1] * basis.next_weight;
    return value;
}

inline bool valid(std::span<const float> coefficients) {
    return coefficients.size() == width && std::ranges::all_of(coefficients, [](float value) {
        return std::isfinite(value) && std::abs(value) <= coefficient_limit;
    });
}

inline std::vector<float> read(const std::filesystem::path& path) {
    if (std::filesystem::file_size(path) > 8 * 1024 * 1024)
        throw std::runtime_error("FDPAIR1 file exceeds 8 MiB");
    std::ifstream input(path);
    std::string magic;
    if (!(input >> magic) || magic != "FDPAIR1") throw std::runtime_error("invalid FDPAIR1 header");
    std::vector<float> coefficients(width);
    for (auto& value : coefficients) {
        if (!(input >> value) || !std::isfinite(value) || std::abs(value) > coefficient_limit)
            throw std::runtime_error("FDPAIR1 requires exactly 84942 finite coefficients in [-2, 2]");
    }
    input >> std::ws;
    if (!input.eof() || input.bad()) throw std::runtime_error("unexpected trailing FDPAIR1 data");
    return coefficients;
}

} // namespace dock::pair_field
