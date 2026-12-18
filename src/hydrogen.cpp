#include "hydrogen.hpp"
#include "chemistry.hpp"

#include <numbers>

namespace dock {
namespace {

using Triplet = std::array<Vec, 3>;

struct Contact {
    Vec position;
    float cutoff_squared;
};

struct Cost {
    float repulsion{};
    bool severe{};
};

Cost evaluate(const Triplet& points, std::span<const Contact> neighbors) {
    Cost cost;
    for (const auto& neighbor : neighbors) {
        for (const Vec p : points) {
            const Vec d = p - neighbor.position;
            const float r2 = dot(d, d);
            if (r2 >= neighbor.cutoff_squared) continue;
            // Shifted repulsive branch of a 12-6 potential, capped at very
            // short distances to handle even coincident input coordinates.
            const float ratio = neighbor.cutoff_squared / std::max(0.25f, r2);
            const float overlap = ratio * ratio * ratio - 1;
            cost.repulsion += overlap * overlap;
            cost.severe |= r2 < 0.64f * neighbor.cutoff_squared;
        }
    }
    return cost;
}

bool relax_one(const Ligand& ligand, const HydrogenRotor& rotor, std::vector<Vec>& p,
               std::vector<Contact>& neighbors) {
    const auto [center, anchor, h] = rotor;
    const Vec bond = p[center] - p[anchor];
    const float axis_length = length(bond);
    if (!(axis_length > 0.5f && axis_length < 3.0f)) return false;
    const Vec axis = bond * (1 / axis_length);
    Triplet start{};
    float reach = 0;
    for (unsigned k = 0; k < 3; ++k) {
        start[k] = p[h[k]] - p[center];
        reach = std::max(reach, length(start[k]));
    }
    neighbors.clear();
    constexpr float hydrogen_radius = 1.1f;
    for (unsigned i = 0; i < p.size(); ++i) {
        // These are exactly the 1-2 and 1-3 exclusions for terminal CH3.
        if (i == center || i == anchor || i == h[0] || i == h[1] || i == h[2]) continue;
        const Vec delta = p[i] - p[center];
        const auto type = ligand.atoms[i].type;
        const float radius = type == Type::hydrogen ? hydrogen_radius : chemistry(type).radius;
        const float cutoff = hydrogen_radius + radius;
        if (dot(delta, delta) < (cutoff + reach) * (cutoff + reach))
            neighbors.push_back({delta, cutoff * cutoff});
    }
    const auto old = evaluate(start, neighbors);
    if (!old.severe) return false;

    // Methyl hydrogens are equivalent. Sample one 120-degree period in
    // five-degree increments. A small torsional cost favors the starting
    // stagger when steric relief is negligible.
    float best_cost = old.repulsion;
    Triplet best = start;
    for (int step = -12; step <= 12; ++step) {
        if (!step) continue;
        const float angle = step * (std::numbers::pi_v<float> / 36);
        const Quaternion q = Quaternion::axis_angle(axis, angle);
        const Triplet candidate{q.rotate(start[0]), q.rotate(start[1]), q.rotate(start[2])};
        const float score = evaluate(candidate, neighbors).repulsion + 1 - std::cos(3 * angle);
        if (score < best_cost) {
            best = candidate;
            best_cost = score;
        }
    }
    if (!(best_cost < old.repulsion)) return false;
    for (unsigned k = 0; k < 3; ++k) p[h[k]] = p[center] + best[k];
    return true;
}

} // namespace

std::vector<HydrogenRotor> hydrogen_rotors(const Ligand& ligand, std::span<const Bond> bonds) {
    // Reject multiple bonds, bridging hydrogens, isotopic substitutions and
    // all polar donors. Rotating the complete triplet is a proper rotation
    // fixing both ends of the only heavy bond, preserving local geometry.
    std::vector<unsigned> degree(ligand.atoms.size());
    for (const auto& b : bonds) {
        ++degree[b.a];
        ++degree[b.b];
    }
    std::vector<HydrogenRotor> rotors;
    for (const auto i : ligand.heavy_atoms) {
        if (degree[i] != 4 || ligand.elements[i] != "C") continue;
        HydrogenRotor rotor{i, i, {}};
        unsigned count = 0;
        for (const auto& b : bonds) {
            if (b.a != i && b.b != i) continue;
            if (b.aromatic || b.order != 1) break;
            const unsigned j = b.a == i ? b.b : b.a;
            if (ligand.atoms[j].type != Type::hydrogen) rotor.anchor = j;
            else if (ligand.elements[j] == "H" && degree[j] == 1 && count < 3)
                rotor.hydrogens[count++] = j;
        }
        if (count == 3 && rotor.anchor != i) rotors.push_back(rotor);
    }
    return rotors;
}

void relax_hydrogens(const Ligand& ligand, std::span<const HydrogenRotor> rotors,
                     std::span<Result> poses) {
    if (rotors.empty()) return;
    std::vector<Contact> neighbors;
    for (auto& pose : poses) {
        // A second sweep can resolve contacts between two moving groups.
        for (int pass = 0; pass < 2; ++pass) {
            bool moved = false;
            for (const auto& rotor : rotors)
                moved |= relax_one(ligand, rotor, pose.coordinates, neighbors);
            if (!moved) break;
        }
    }
}

} // namespace dock
