#include "chemistry.hpp"
#include "ring.hpp"

#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace dock {
namespace {

struct Element {
    std::string_view symbol;
    Type type;
    float covalent_radius;
};

constexpr std::array elements{
    Element{"H", Type::hydrogen, 0.31f}, Element{"D", Type::hydrogen, 0.31f},
    Element{"C", Type::carbon, 0.76f}, Element{"N", Type::nitrogen, 0.71f},
    Element{"O", Type::oxygen, 0.66f}, Element{"S", Type::sulfur, 1.05f},
    Element{"P", Type::phosphorus, 1.07f}, Element{"F", Type::fluorine, 0.57f},
    Element{"CL", Type::chlorine, 1.02f}, Element{"BR", Type::bromine, 1.20f},
    Element{"I", Type::iodine, 1.39f}, Element{"SI", Type::polar_carbon, 1.11f},
    Element{"B", Type::polar_carbon, 0.84f}, Element{"SE", Type::sulfur, 1.20f},
    Element{"MG", Type::metal, 1.41f}, Element{"MN", Type::metal, 1.39f},
    Element{"ZN", Type::metal, 1.22f}, Element{"CA", Type::metal, 1.76f},
    Element{"FE", Type::metal, 1.32f}, Element{"CU", Type::metal, 1.32f},
    Element{"CO", Type::metal, 1.26f}, Element{"NI", Type::metal, 1.24f},
    Element{"NA", Type::metal, 1.66f}, Element{"K", Type::metal, 2.03f},
};

const Element& element_of(const ChemicalAtom& atom) {
    const auto found = std::ranges::find(elements, atom.element, &Element::symbol);
    if (found == elements.end()) {
        throw std::runtime_error("unsupported element " + atom.element + " at " + atom.name);
    }
    return *found;
}

bool is_hetero(const ChemicalAtom& atom) {
    return atom.element != "C" && atom.element != "H" && atom.element != "D";
}

struct Neighbor {
    unsigned atom, bond;
};

using Graph = std::vector<std::vector<Neighbor>>;

bool bonded_to_multiple(std::span<const ChemicalAtom> atoms, std::span<const Bond> bonds,
                        const Graph& graph, unsigned atom, std::string_view element) {
    return std::ranges::any_of(graph[atom], [&](Neighbor neighbor) {
        const auto& bond = bonds[neighbor.bond];
        return bond.order >= 2 && !bond.aromatic && atoms[neighbor.atom].element == element;
    });
}

bool resonance_bond(std::span<const ChemicalAtom> atoms, std::span<const Bond> bonds,
                    const Graph& graph, unsigned a, unsigned b) {
    const auto& first = atoms[a].element;
    const auto& second = atoms[b].element;
    if (first == "S" || first == "P") {
        return second == "N" && bonded_to_multiple(atoms, bonds, graph, a, "O");
    }
    if (first != "C" || atoms[a].aromatic || (second != "N" && second != "O")) return false;
    return bonded_to_multiple(atoms, bonds, graph, a, "O")
        || bonded_to_multiple(atoms, bonds, graph, a, "S")
        || (second == "N" && bonded_to_multiple(atoms, bonds, graph, a, "N"));
}

// In a supplied microstate, the choice of which terminal atom carries a
// formal charge can be an arbitrary choice of resonance structure. Share
// the native group's electrostatic weight across equivalent terminal sites.
Type terminal_oxygen(std::span<const ChemicalAtom> atoms, std::span<const Bond> bonds,
                     const Graph& graph, unsigned index) {
    const auto fallback = atoms[index].charge < 0 ? Type::negative_oxygen : Type::oxygen_acceptor;
    if (graph[index].size() != 1) return fallback;
    const unsigned center = graph[index].front().atom;
    const auto& group = atoms[center];
    if (group.element != "C" && group.element != "P" && group.element != "S" &&
        !(group.element == "N" && group.charge == 1)) return fallback;
    unsigned oxo = 0, anions = 0;
    for (const auto [other, bond] : graph[center]) {
        if (atoms[other].element != "O" || graph[other].size() != 1 || bonds[bond].aromatic) continue;
        oxo += atoms[other].charge == 0 && bonds[bond].order == 2;
        anions += atoms[other].charge == -1 && bonds[bond].order == 1;
    }
    if (!oxo || !anions) return fallback;
    if (group.element == "N" && oxo == 1 && anions == 1) return Type::oxygen_acceptor;
    if (group.charge != 0) return fallback;
    if (oxo == anions) return Type::carboxylate_oxygen;
    if (oxo == 2 && anions == 1) return Type::sulfonate_oxygen;
    if (oxo == 1 && anions == 2) return Type::phosphate_oxygen;
    return fallback;
}

Type ligand_type(std::span<const ChemicalAtom> atoms, std::span<const Bond> bonds,
                 const Graph& graph, unsigned index, Type base, LigandProtonation protonation) {
    const auto& atom = atoms[index];
    const bool supplied = protonation == LigandProtonation::supplied;
    bool has_hydrogen = false, has_hetero = false, conjugated = false, sulfonamide = false;
    bool amidine = false, acidic_oxygen = false;
    unsigned positive_group_size = 0;
    unsigned heavy_degree = 0, heavy_order = 0;
    for (const auto [neighbor, bond] : graph[index]) {
        if (atoms[neighbor].element == "H" || atoms[neighbor].element == "D") {
            has_hydrogen = true;
            continue;
        }
        ++heavy_degree;
        heavy_order += bonds[bond].order;
        has_hetero |= is_hetero(atoms[neighbor]);
        if (base == Type::nitrogen && atoms[neighbor].element == "C"
            && !atom.aromatic && !atoms[neighbor].aromatic) {
            const auto count_nitrogen = std::ranges::count_if(graph[neighbor], [&](Neighbor next) {
                return atoms[next.atom].element == "N" && !atoms[next.atom].aromatic;
            });
            if (count_nitrogen >= 2 && bonded_to_multiple(atoms, bonds, graph, neighbor, "N")) {
                amidine = true;
                if (supplied && std::ranges::any_of(graph[neighbor], [&](Neighbor next) {
                        const auto& candidate = atoms[next.atom];
                        return candidate.element == "N" && candidate.charge == 1 && bonds[next.bond].order == 2;
                    })) positive_group_size = static_cast<unsigned>(count_nitrogen);
            }
        }
        if (bonds[bond].order == 1 && !bonds[bond].aromatic) {
            conjugated |= resonance_bond(atoms, bonds, graph, neighbor, index);
            sulfonamide |= atoms[neighbor].element == "S"
                && bonded_to_multiple(atoms, bonds, graph, neighbor, "O");
            if (supplied && base == Type::oxygen) {
                const auto& element = atoms[neighbor].element;
                acidic_oxygen |= (element == "C" || element == "P" || element == "S")
                    && bonded_to_multiple(atoms, bonds, graph, neighbor, "O");
            }
        }
    }
    if (base == Type::carbon) return has_hetero ? Type::polar_carbon : Type::carbon;
    if (base == Type::oxygen) {
        if (supplied && !has_hydrogen) return terminal_oxygen(atoms, bonds, graph, index);
        if (supplied && acidic_oxygen) return Type::oxygen_donor;
        if (atom.charge < 0) return Type::negative_oxygen;
        return has_hydrogen ? Type::oxygen_both : Type::oxygen_acceptor;
    }
    if (supplied && base == Type::sulfur && atom.charge < 0) return Type::negative_sulfur;
    if (base == Type::sulfur && !atom.aromatic && graph[index].size() <= 2) {
        return Type::sulfur_acceptor;
    }
    if (base != Type::nitrogen) return base;
    if (supplied && atom.charge < 0) {
        return has_hydrogen ? Type::negative_nitrogen_donor : Type::negative_nitrogen;
    }
    if (positive_group_size == 2) {
        return has_hydrogen ? Type::histidinium_nitrogen : Type::shared_aprotic_nitrogen;
    }
    if (positive_group_size == 3) {
        return has_hydrogen ? Type::guanidinium_donor : Type::guanidinium_aprotic;
    }
    // A nitro group is polar but is not an exposed cationic amine.
    if (supplied && atom.charge == 1 && bonded_to_multiple(atoms, bonds, graph, index, "O") &&
        std::ranges::any_of(graph[index], [&](Neighbor next) {
            return atoms[next.atom].element == "O" && atoms[next.atom].charge == -1;
        })) return Type::nitrogen;
    if (atom.charge > 0 || (!supplied && amidine)) {
        return has_hydrogen ? Type::positive_nitrogen : Type::positive_aprotic_nitrogen;
    }
    if (sulfonamide && has_hydrogen) return Type::sulfonamide_nitrogen;
    const bool alkyl_amine = !atom.aromatic && !conjugated && heavy_degree == heavy_order
        && heavy_degree > 0 && heavy_degree <= 3
        && std::ranges::all_of(graph[index], [&](Neighbor neighbor) {
            const auto& bonded = atoms[neighbor.atom];
            return !bonded.aromatic && (bonded.element == "C" || bonded.element == "H"
                                      || bonded.element == "D");
        });
    if (!supplied && alkyl_amine) return Type::positive_nitrogen;
    if (conjugated || (atom.aromatic && has_hydrogen)) {
        return has_hydrogen ? Type::nitrogen_donor : Type::nitrogen;
    }
    return has_hydrogen ? Type::nitrogen_both : Type::nitrogen_acceptor;
}

constexpr auto unassigned = std::numeric_limits<unsigned>::max();

ReceptorRole receptor_role(const ChemicalAtom& atom) {
    if ((atom.element == "O" && (atom.name == "O" || atom.name == "OXT"))
        || (atom.element == "N" && atom.name == "N")) return ReceptorRole::backbone_polar;
    if (atom.element != "C") return ReceptorRole::other;
    const auto& name = atom.name;
    const auto& residue = atom.residue;
    const bool phenyl = (residue == "PHE" || residue == "TYR")
        && (name == "CG" || name.starts_with("CD") || name.starts_with("CE") || name == "CZ");
    const bool indole = residue == "TRP"
        && (name == "CG" || name.starts_with("CD") || name == "CE2" || name == "CE3"
            || name.starts_with("CZ") || name == "CH2");
    const bool imidazole = (residue == "HIS" || residue == "HID" || residue == "HIE" || residue == "HIP"
                         || residue == "HSD" || residue == "HSE" || residue == "HSP")
        && (name == "CG" || name == "CD2" || name == "CE1");
    return phenyl || indole || imidazole ? ReceptorRole::aromatic_carbon : ReceptorRole::other;
}

} // namespace

Chemistry chemistry(Type type) {
    constexpr std::array<Chemistry, type_count> properties{{
        {0.00f, false, false, false}, // hydrogen
        {1.76f, true,  false, false}, {1.73f, false, false, false},
        {1.61f, false, false, false}, {1.61f, false, true,  false},
        {1.61f, false, false, true},  {1.61f, false, true,  true},
        {1.53f, false, false, false}, {1.53f, false, true,  false},
        {1.53f, false, false, true},  {1.53f, false, true,  true},
        {1.86f, false, false, false}, {1.92f, false, false, false},
        {1.49f, true,  false, false}, {1.79f, true,  false, false},
        {1.91f, true,  false, false}, {2.04f, true,  false, false},
        {1.26f, false, false, false},
        {1.86f, false, false, true},
        {1.61f, false, true,  false,  0.65f},
        {1.53f, false, false, true,  -0.60f},
        {1.61f, false, true,  false},
        {1.61f, false, false, false,  0.65f},
        {1.61f, false, true,  false,  0.325f}, // Histidinium or amidinium donor
        {1.61f, false, false, false,  0.325f},
        {1.61f, false, true,  false,  0.65f / 3},
        {1.61f, false, false, false,  0.65f / 3},
        {1.61f, false, false, true,  -0.60f},
        {1.61f, false, true,  true,  -0.60f},
        {1.86f, false, false, true,  -0.60f},
        {1.53f, false, false, true,  -0.30f},
        {1.53f, false, false, true,  -0.20f},
        {1.53f, false, false, true,  -0.40f},
    }};
    return properties[type_index(type)];
}

bool metal_element(const std::string& element) {
    const auto found = std::ranges::find(elements, element, &Element::symbol);
    return found != elements.end() && found->type == Type::metal;
}

std::vector<Atom> prepare_receptor(std::span<const ChemicalAtom> input) {
    std::vector<Atom> receptor;
    std::vector<float> radii;
    receptor.reserve(input.size());
    radii.reserve(input.size());
    for (const auto& atom : input) {
        const auto& element = element_of(atom);
        auto type = element.type;
        const auto& name = atom.name;
        const auto& residue = atom.residue;
        if (type == Type::oxygen) {
            if (name == "OXT" || (residue == "ASP" && name.starts_with("OD"))
                || (residue == "GLU" && name.starts_with("OE"))) {
                type = Type::negative_oxygen;
            } else if ((residue == "SER" && name == "OG")
                       || (residue == "THR" && name == "OG1")
                       || (residue == "TYR" && name == "OH")) {
                type = Type::oxygen_both;
            } else {
                type = Type::oxygen_acceptor;
            }
        } else if (type == Type::nitrogen) {
            if ((residue == "LYS" && name == "NZ")
                || (residue == "ARG" && (name == "NE" || name.starts_with("NH")))) {
                type = Type::positive_nitrogen;
            } else if (residue == "HIS" && name == "NE2") {
                type = Type::nitrogen_acceptor;
            } else {
                type = name == "N" && residue == "PRO" ? Type::nitrogen : Type::nitrogen_donor;
            }
        } else if (type == Type::sulfur && (residue == "MET" || residue == "MSE")) {
            type = Type::sulfur_acceptor;
        }
        receptor.push_back({atom.position, type, 0, {}, receptor_role(atom)});
        radii.push_back(element.covalent_radius);
    }
    std::vector<unsigned> order(input.size());
    std::vector<Vec> away_from_bonds(input.size());
    std::vector<Vec> towards_hydrogen(input.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, {}, [&](unsigned i) { return input[i].position.x; });
    for (unsigned i = 0; i < order.size(); ++i) {
        const unsigned a = order[i];
        for (unsigned j = i + 1; j < order.size(); ++j) {
            const unsigned b = order[j];
            const Vec separation = input[b].position - input[a].position;
            if (separation.x > 2.5f) break;
            const bool polar_a = receptor[a].type == Type::carbon && is_hetero(input[b]);
            const bool polar_b = receptor[b].type == Type::carbon && is_hetero(input[a]);
            if (receptor[a].type == Type::metal || receptor[b].type == Type::metal) continue;
            const float threshold = radii[a] + radii[b] + 0.23f;
            const float squared = dot(separation, separation);
            if (squared < 0.36f || squared > threshold * threshold) continue;
            if (polar_a) receptor[a].type = Type::polar_carbon;
            if (polar_b) receptor[b].type = Type::polar_carbon;
            const Vec direction = separation * (1 / std::sqrt(squared));
            if (receptor[a].type == Type::hydrogen) towards_hydrogen[b] -= direction;
            else if (receptor[b].type == Type::hydrogen) towards_hydrogen[a] += direction;
            else {
                away_from_bonds[a] -= direction;
                away_from_bonds[b] += direction;
            }
        }
    }
    for (unsigned i = 0; i < receptor.size(); ++i) {
        const auto properties = chemistry(receptor[i].type);
        if (!properties.donor && !properties.acceptor) continue;
        const Vec hydrogen_direction = towards_hydrogen[i];
        const Vec axis = properties.donor && !properties.acceptor
                      && dot(hydrogen_direction, hydrogen_direction) > 0.1f
                       ? hydrogen_direction : away_from_bonds[i];
        const float norm = length(axis);
        if (norm > 0.1f) receptor[i].polar_axis = axis * (1 / norm);
    }
    std::erase_if(receptor, [](const Atom& atom) { return atom.type == Type::hydrogen; });
    if (receptor.empty()) throw std::runtime_error("receptor has no heavy atoms");
    return receptor;
}

Ligand prepare_ligand(std::string id, std::span<const ChemicalAtom> input,
                      std::span<const Bond> bonds, LigandProtonation protonation) {
    Graph graph(input.size());
    for (unsigned i = 0; i < bonds.size(); ++i) {
        const auto& bond = bonds[i];
        graph[bond.a].push_back({bond.b, i});
        graph[bond.b].push_back({bond.a, i});
    }
    Ligand ligand{};
    ligand.id = std::move(id);
    Vec center{};
    std::vector<bool> hydrogen;
    for (unsigned i = 0; i < input.size(); ++i) {
        const auto& atom = input[i];
        const auto base = element_of(atom).type;
        hydrogen.push_back(base == Type::hydrogen);
        ligand.atoms.push_back({atom.position, ligand_type(input, bonds, graph, i, base, protonation), 0});
        ligand.names.push_back(atom.name);
        ligand.elements.push_back(atom.element);
        ligand.aromatic.push_back(atom.aromatic);
        if (hydrogen.back()) continue;
        ligand.heavy_atoms.push_back(i);
        center += atom.position;
    }
    if (ligand.heavy_atoms.empty()) throw std::runtime_error(ligand.id + " has no heavy atoms");
    for (const auto& bond : bonds) {
        if (bond.aromatic) ligand.aromatic[bond.a] = ligand.aromatic[bond.b] = true;
    }
    for (const auto i : ligand.heavy_atoms) {
        const auto c = chemistry(ligand.atoms[i].type);
        if (!c.donor && !c.acceptor && c.charge == 0) continue;
        PolarNeighbors polar{i, {}, 0};
        for (const auto neighbor : graph[i]) {
            if (hydrogen[neighbor.atom]) continue;
            if (polar.count == polar.neighbors.size()) {
                polar.count = 0;
                break;
            }
            polar.neighbors[polar.count++] = neighbor.atom;
        }
        if (polar.count) ligand.polar_neighbors.push_back(polar);
    }
    center = center * (1.0f / ligand.heavy_atoms.size());
    for (auto& atom : ligand.atoms) atom.position -= center;

    std::vector<unsigned> queued_at(input.size(), unassigned);
    std::vector<unsigned> queue;
    queue.reserve(input.size());
    std::vector<bool> rotatable(bonds.size());
    const auto internal = [&](unsigned atom) {
        return std::ranges::count_if(graph[atom], [&](Neighbor next) {
            return !hydrogen[next.atom];
        }) > 1;
    };
    for (unsigned i = 0; i < bonds.size(); ++i) {
        const auto [a, b, order, aromatic] = bonds[i];
        // Some CCD entries flag single bonds between aromatic systems as
        // aromatic. Only a single bond that disconnects the graph can rotate.
        if (order != 1 || (aromatic && !(input[a].aromatic && input[b].aromatic))
            || hydrogen[a] || hydrogen[b] || !internal(a) || !internal(b)
            || resonance_bond(input, bonds, graph, a, b)
            || resonance_bond(input, bonds, graph, b, a)) continue;
        queue.assign(1, a);
        queued_at[a] = i;
        for (std::size_t j = 0; j < queue.size() && queued_at[b] != i; ++j) {
            for (const auto next : graph[queue[j]]) {
                if (next.bond == i || queued_at[next.atom] == i) continue;
                queued_at[next.atom] = i;
                queue.push_back(next.atom);
            }
        }
        rotatable[i] = queued_at[b] != i;
    }

    std::vector<unsigned> component(input.size(), unassigned);
    std::vector<std::vector<unsigned>> groups;
    std::vector<unsigned> sizes;
    for (unsigned i = 0; i < input.size(); ++i) {
        if (component[i] != unassigned) continue;
        const unsigned current = static_cast<unsigned>(groups.size());
        auto& members = groups.emplace_back(1, i);
        component[i] = current;
        unsigned heavy = 0;
        for (std::size_t j = 0; j < members.size(); ++j) {
            heavy += !hydrogen[members[j]];
            for (const auto next : graph[members[j]]) {
                if (rotatable[next.bond] || component[next.atom] != unassigned) continue;
                component[next.atom] = current;
                members.push_back(next.atom);
            }
        }
        sizes.push_back(heavy);
    }
    const unsigned root = static_cast<unsigned>(std::ranges::max_element(sizes) - sizes.begin());
    std::vector<unsigned> group_ids(groups.size(), unassigned);
    std::vector<unsigned> visit_order{root};
    group_ids[root] = 0;
    for (std::size_t i = 0; i < visit_order.size(); ++i) {
        const auto current = visit_order[i];
        for (const auto atom : groups[current]) {
            ligand.atoms[atom].group = group_ids[current];
            for (const auto next : graph[atom]) {
                const auto child = component[next.atom];
                if (group_ids[child] != unassigned) continue;
                const Vec pivot = ligand.atoms[atom].position;
                const Vec axis = ligand.atoms[next.atom].position - pivot;
                const float axis_length = length(axis);
                if (axis_length < 0.5f || axis_length > 3) {
                    throw std::runtime_error(ligand.id + " has an invalid rotatable bond length");
                }
                const bool conjugated = input[atom].aromatic && input[next.atom].aromatic;
                const auto reference = [&](unsigned end, unsigned other) {
                    unsigned best = end;
                    float projection = 0;
                    for (const auto neighbor : graph[end]) {
                        if (neighbor.atom == other || hydrogen[neighbor.atom]) continue;
                        const auto offset = input[neighbor.atom].position - input[end].position;
                        const auto perpendicular = cross(offset, axis);
                        const float squared = dot(perpendicular, perpendicular);
                        if (squared > projection) {
                            best = neighbor.atom;
                            projection = squared;
                        }
                    }
                    return best;
                };
                ligand.torsions.push_back({group_ids[current], pivot, axis * (1 / axis_length),
                                           conjugated ? 2u : 3u, 0, atom, next.atom,
                                           reference(atom, next.atom), reference(next.atom, atom)});
                group_ids[child] = static_cast<unsigned>(ligand.torsions.size());
                visit_order.push_back(child);
            }
        }
    }
    if (visit_order.size() != groups.size()) {
        throw std::runtime_error(ligand.id + " contains disconnected components");
    }

    std::ranges::fill(queued_at, unassigned);
    float squared_radius = 0;
    for (const auto i : ligand.heavy_atoms) {
        const auto& atom = ligand.atoms[i];
        squared_radius += dot(atom.position, atom.position);
        if (ligand.torsions.empty()) continue;
        queue.assign(1, i);
        queued_at[i] = i;
        std::size_t begin = 0;
        std::size_t third_shell = 0;
        for (int depth = 0; depth < 3; ++depth) {
            const auto end = queue.size();
            if (depth == 2) third_shell = end;
            for (; begin < end; ++begin) {
                for (const auto next : graph[queue[begin]]) {
                    if (queued_at[next.atom] == i) continue;
                    queued_at[next.atom] = i;
                    queue.push_back(next.atom);
                }
            }
        }
        for (const auto j : std::span(queue).subspan(third_shell)) {
            const auto& other = ligand.atoms[j];
            if (hydrogen[j] || j <= i || atom.group == other.group) continue;
            const float radius = chemistry(atom.type).radius + chemistry(other.type).radius;
            ligand.one_four_pairs.push_back({i, j, radius, radius * radius});
        }
        for (const auto j : ligand.heavy_atoms) {
            const auto& other = ligand.atoms[j];
            if (j <= i || atom.group == other.group || queued_at[j] == i) continue;
            const float radius = chemistry(atom.type).radius + chemistry(other.type).radius;
            ligand.clash_pairs.push_back({i, j, radius, radius * radius});
        }
    }
    ligand.rotation_scale = 1 / std::max(1.0f, std::sqrt(squared_radius / ligand.heavy_atoms.size()));
    ligand.alternate_geometries = ring_alternates(input, bonds);
    ligand.hydrogen_rotors = hydrogen_rotors(ligand, bonds);
    return ligand;
}

} // namespace dock
