#include "ring.hpp"

namespace dock {
namespace {

struct Edge { unsigned atom, bond; };
using Graph = std::vector<std::vector<Edge>>;

bool hydrogen(const ChemicalAtom& atom) {
    return atom.element == "H" || atom.element == "D";
}

// The shortest path left when we remove a bond identifies its smallest
// cycle. The area normal gives a translation-independent measure of pucker.
bool puckered(std::span<const ChemicalAtom> atoms, const std::vector<unsigned>& cycle) {
    Vec center{}, normal{};
    for (auto i : cycle) center += atoms[i].position;
    center = center * (1.0f / cycle.size());
    Vec previous = atoms[cycle.back()].position - center;
    for (auto i : cycle) {
        const Vec current = atoms[i].position - center;
        normal += cross(previous, current);
        previous = current;
    }
    const float threshold = 0.2f * length(normal);
    return threshold > 0 && std::ranges::any_of(cycle, [&](unsigned i) {
        return std::abs(dot(atoms[i].position - center, normal)) > threshold;
    });
}

// Invert the coordinates of the entire fused ring system together. At each
// tetrahedral site, also reflect every attached branch through the plane of
// the two ring bonds. Both ring bonds lie in that plane, so the local frame
// and the whole branch undergo a proper rotation. This preserves tetrahedral
// handedness, bond lengths and valence angles, including explicit hydrogens.
std::vector<Vec> invert(std::span<const ChemicalAtom> atoms, std::span<const Bond> bonds,
                        const Graph& graph, const std::vector<bool>& cyclic,
                        const std::vector<unsigned>& system) {
    const Vec origin = atoms[system.front()].position;
    std::vector<Vec> positions;
    positions.reserve(atoms.size());
    for (const auto& atom : atoms) positions.push_back(origin * 2 - atom.position);
    std::vector<unsigned> branch;
    std::vector<bool> seen(atoms.size());
    for (const auto i : system) seen[i] = true;
    for (const auto i : system) {
        const Vec center = atoms[i].position;
        std::array<Vec, 3> ring{};
        unsigned degree = 0;
        branch.clear();
        for (const auto [j, bond] : graph[i]) {
            if (cyclic[bond]) {
                if (degree == ring.size()) return {};
                ring[degree++] = atoms[j].position - center;
            } else {
                // Avoid exocyclic double bonds with stereochemical constraints.
                if (bonds[bond].order > 1 && graph[j].size() > 1) return {};
                branch.push_back(j);
                seen[j] = true;
            }
        }
        Vec normal = cross(ring[0], ring[1]);
        const float norm = length(normal);
        if (norm < 1e-4f) return {};
        normal = normal * (1 / norm);
        if (degree == 3) {
            // Only planar aromatic junctions can safely share the inversion.
            if (!atoms[i].aromatic || !branch.empty()
                || std::abs(dot(normal, ring[2])) > 0.08f) return {};
            continue;
        }
        // A trigonal site has no tetrahedral handedness to restore. Choose
        // a plane through the substituent bond and its next bond instead.
        // This keeps their torsional relationship to the inverted scaffold,
        // avoiding artificial twists of neighboring rings.
        if (branch.size() == 1 && (atoms[i].aromatic ||
            std::ranges::any_of(graph[i], [&](Edge e) { return bonds[e.bond].order == 2; }))) {
            const unsigned j = branch.front();
            const Vec axis = atoms[j].position - center;
            for (const auto edge : graph[j]) {
                if (edge.atom == i || hydrogen(atoms[edge.atom])) continue;
                const Vec plane = cross(axis, atoms[edge.atom].position - center);
                const float size = length(plane);
                if (size > 1e-4f) normal = plane * (1 / size);
                break;
            }
        }
        for (std::size_t k = 0; k < branch.size(); ++k) {
            const unsigned j = branch[k];
            positions[j] += normal * (2 * dot(normal, atoms[j].position - center));
            for (const auto edge : graph[j]) {
                if (seen[edge.atom]) continue;
                seen[edge.atom] = true;
                branch.push_back(edge.atom);
            }
        }
    }
    // Exclude newly introduced severe contacts even within rigid groups,
    // where the flexible-bond clash list would never see them.
    for (unsigned i = 0; i < atoms.size(); ++i) {
        if (hydrogen(atoms[i])) continue;
        for (unsigned j = 0; j < i; ++j) {
            if (hydrogen(atoms[j])) continue;
            const Vec d = positions[i] - positions[j];
            if (dot(d, d) < 2.2f * 2.2f &&
                length(d) + 0.2f < length(atoms[i].position - atoms[j].position)) return {};
        }
    }
    return positions;
}

} // namespace

std::vector<std::vector<Vec>> ring_alternates(std::span<const ChemicalAtom> atoms,
                                               std::span<const Bond> bonds) {
    Graph graph(atoms.size());
    for (unsigned k = 0; k < bonds.size(); ++k) {
        const auto& bond = bonds[k];
        graph[bond.a].push_back({bond.b, k});
        graph[bond.b].push_back({bond.a, k});
    }
    std::vector<bool> cyclic(bonds.size()), flexible(atoms.size());
    const auto unset = static_cast<unsigned>(atoms.size());
    std::vector<unsigned> parent(atoms.size()), queue, cycle;
    for (unsigned k = 0; k < bonds.size(); ++k) {
        const auto [a, b, order, aromatic] = bonds[k];
        if (graph[a].size() < 2 || graph[b].size() < 2) continue;
        std::fill(parent.begin(), parent.end(), unset);
        parent[a] = a;
        queue.assign(1, a);
        for (std::size_t h = 0; h < queue.size() && parent[b] == unset; ++h) {
            const unsigned current = queue[h];
            for (const auto [j, bond] : graph[current]) {
                if (bond == k || parent[j] != unset) continue;
                parent[j] = current;
                queue.push_back(j);
            }
        }
        if (parent[b] == unset) continue;
        cyclic[k] = true;
        if (aromatic || order != 1) continue;
        cycle.assign(1, b);
        while (cycle.back() != a) cycle.push_back(parent[cycle.back()]);
        if (cycle.size() >= 6 && cycle.size() <= 8 && puckered(atoms, cycle)) {
            flexible[a] = flexible[b] = true;
        }
    }

    // Require a substituted saturated carbon in a puckered 6–8 membered
    // ring. Generate at most one inversion per system and no cross-products.
    std::vector<std::vector<Vec>> result;
    std::vector<bool> visited(atoms.size());
    for (unsigned i = 0; i < atoms.size() && result.size() < 3; ++i) {
        if (visited[i] || !flexible[i] || atoms[i].aromatic || atoms[i].element != "C") continue;
        bool substituted = false, saturated = true;
        for (const auto [j, bond] : graph[i]) {
            if (!cyclic[bond] && !hydrogen(atoms[j])) substituted = true;
            if (bonds[bond].order != 1 || bonds[bond].aromatic) saturated = false;
        }
        if (!substituted || !saturated) continue;
        visited[i] = true;
        queue.assign(1, i);
        for (std::size_t h = 0; h < queue.size(); ++h) {
            for (const auto [j, bond] : graph[queue[h]]) {
                if (!cyclic[bond] || visited[j]) continue;
                visited[j] = true;
                queue.push_back(j);
            }
        }
        auto alternate = invert(atoms, bonds, graph, cyclic, queue);
        if (!alternate.empty()) result.push_back(std::move(alternate));
    }
    return result;
}

} // namespace dock
