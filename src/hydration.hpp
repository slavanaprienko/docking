#pragma once

#include "dock.hpp"

namespace dock::detail {

inline float log_one_plus_exp(float x) {
    return std::max(0.f, x) + std::log1p(std::exp(-std::abs(x)));
}

// At each site, sum the Boltzmann weights of unoccupied and occupied water.
// The score is relative to the same site without a ligand.
inline float hydration_energy(const Ligand& ligand, std::span<const Vec> points, Vec offset,
                              std::span<const HydrationSite> sites, float weight, float bridge_weight,
                              std::span<Vec> gradients, std::span<Vec> overlap_gradients, Vec& total) {
    constexpr float temperature = .8f;
    constexpr float clash_weight = 7.f;
    constexpr float bond_weight = 2.2f;
    float result = 0;
    for (const auto& site : sites) {
        float overlap_energy = 0;
        float best_bond = 0;
        unsigned bond_atom = 0;
        Vec bond_gradient{};
        for (const auto i : ligand.heavy_atoms) {
            overlap_gradients[i] = {};
            const Vec separation = points[i] + offset - site.position;
            const float squared = dot(separation, separation);
            if (squared >= 25.f) continue;
            const auto type = chemistry(ligand.atoms[i].type);
            const float distance = std::sqrt(squared);
            const Vec direction = separation * (1.f / std::max(distance, .001f));
            const float overlap = std::max(0.f, type.radius + 1.22f - distance);
            overlap_energy += clash_weight * overlap * overlap;
            overlap_gradients[i] = direction * (-2.f * clash_weight * overlap);
            if (bridge_weight == 0 || !site.directions || !(type.donor || type.acceptor)) continue;

            const float radial = (distance - 2.85f) / .38f;
            const float shell = std::exp(-radial * radial);
            if (bond_weight * shell <= best_bond) continue;
            float angle_error = 0;
            Vec angle_gradient{};
            for (const auto receptor : std::span(site.receptor_directions).first(site.directions)) {
                const float cosine = dot(direction, receptor);
                const float error = cosine + 1.f / 3.f;
                angle_error += error * error;
                angle_gradient += (receptor - direction * cosine) * error;
            }
            const float angular_scale = 1.f / (.55f * .55f * site.directions);
            const float angular = .72f * std::exp(-angle_error * angular_scale);
            const float quality = (angular + .28f) * bond_weight * shell;
            if (quality <= best_bond) continue;
            best_bond = quality;
            bond_atom = i;
            bond_gradient = direction * (-2.f * radial / .38f * quality)
                - angle_gradient * (2.f * angular * angular_scale * bond_weight * shell
                                     / std::max(distance, .001f));
        }
        const float occupied_energy = overlap_energy - bridge_weight * best_bond;
        if (occupied_energy == 0 && overlap_energy == 0 && best_bond == 0) continue;
        const float log_odds = std::log(site.occupancy) - std::log1p(-site.occupancy);
        const float shifted = log_odds - occupied_energy / temperature;
        result += weight * temperature * (log_one_plus_exp(log_odds) - log_one_plus_exp(shifted));
        const float occupied = std::exp(-std::abs(shifted));
        const float derivative = weight * (shifted >= 0 ? 1.f : occupied) / (1.f + occupied);
        if (best_bond > 0) overlap_gradients[bond_atom] -= bond_gradient * bridge_weight;
        for (const auto i : ligand.heavy_atoms) {
            const Vec gradient = overlap_gradients[i] * derivative;
            gradients[i] += gradient;
            total += gradient;
        }
    }
    return result;
}

} // namespace dock::detail
