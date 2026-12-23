#pragma once

#include "dock.hpp"

namespace dock::native_interaction {

inline constexpr float cutoff = 7.0f;

inline float bell(float value) {
    return std::exp(-value * value);
}

struct PairScore {
    float base, hydrogen_bond;
};

inline PairScore interaction(Type ligand_type, Type receptor_type, float distance) {
    const auto ligand = chemistry(ligand_type);
    const auto receptor = chemistry(receptor_type);
    const float contact = ligand.radius + receptor.radius;
    const float gap = distance - contact;
    const bool hydrogen_bond = (ligand.donor && receptor.acceptor)
                            || (ligand.acceptor && receptor.donor);
    const bool metal_contact = receptor_type == Type::metal
        && (ligand.acceptor || ligand_type == Type::sulfonamide_nitrogen);
    const float overlap = std::max(0.0f, contact - (metal_contact ? 0.80f : 0.24f) - distance);
    float score = 5.5f * overlap * overlap;
    score -= (ligand.hydrophobic && receptor.hydrophobic ? 0.24f : 0.12f)
             * bell((gap - 0.35f) / 0.88f);
    if (metal_contact) score -= 3.2f * bell((distance - 2.12f) / 0.30f);
    if (ligand.charge != 0 && receptor.charge != 0) {
        score += 2.4f * ligand.charge * receptor.charge * bell((distance - 3.08f) / 1.35f);
    }
    const float edge = std::clamp(cutoff - distance, 0.0f, 1.0f);
    const float taper = edge * edge * (3 - 2 * edge);
    const float polar = hydrogen_bond ? -1.65f * bell((distance - 2.92f) / 0.44f) : 0;
    return {score * taper, polar * taper};
}

} // namespace dock::native_interaction
