#include "dock.hpp"

#include <fstream>
#include <locale>
#include <stdexcept>
#include <unordered_map>

namespace dock {
namespace {

constexpr float cutoff_squared = 49.0f;
constexpr unsigned resolution = 64;
constexpr unsigned bins = static_cast<unsigned>(cutoff_squared) * resolution + 1;

float bell(float x) { return std::exp(-x * x); }

struct Radial {
    std::array<float, hydrogen_bond + 1> terms{};
    std::array<float, hydrophobic_plateau - short_range_contact + 1> extra{};
    float polar_match{};
};

Radial radial_terms(Type ligand_type, Type receptor_type, float distance) {
    const auto ligand = chemistry(ligand_type);
    const auto receptor = chemistry(receptor_type);
    const float gap = distance - ligand.radius - receptor.radius;
    const bool coordinates_metal = receptor_type == Type::metal
        && (ligand.acceptor || ligand_type == Type::sulfonamide_nitrogen);
    const float overlap = std::max(0.0f, -gap - (coordinates_metal ? 0.80f : 0.24f));
    const float edge = std::clamp(7.0f - distance, 0.0f, 1.0f);
    const float taper = edge * edge * (3 - 2 * edge);
    const float contact = bell((gap - 0.35f) / 0.88f) * taper;
    const float coordination = coordinates_metal ? bell((distance - 2.12f) / 0.30f) * taper : 0;
    const float ions = bell((distance - 3.08f) / 1.35f) * taper;
    const float charge = 2.4f * ligand.charge * receptor.charge;
    const bool hydrogen = (ligand.donor && receptor.acceptor) || (ligand.acceptor && receptor.donor);
    Radial radial;
    radial.terms = {5.5f * overlap * overlap * taper, -0.12f * contact,
                    ligand.hydrophobic && receptor.hydrophobic ? -0.12f * contact : 0,
                    -3.2f * coordination, std::min(0.0f, charge) * ions, std::max(0.0f, charge) * ions,
                    hydrogen ? -1.65f * bell((distance - 2.92f) / 0.44f) * taper : 0};
    radial.extra = {-0.12f * bell(gap / 0.5f) * taper,
                    -0.02f * bell((gap - 3.0f) / 2.0f) * taper,
                    ligand.hydrophobic && receptor.hydrophobic
                        ? -0.05f * std::clamp(1.5f - gap, 0.0f, 1.0f) * taper : 0};
    radial.polar_match = std::max(coordination, charge < 0 ? ions : 0);
    return radial;
}

struct Neighbor {
    const Radial* lower;
    float fraction, angular;
    ReceptorRole role;
};

class Field {
public:
    Field(std::span<const Atom> sites, std::span<const Type> types)
        : width_(types.size()), types_(types) {
        for (const auto& site : sites) {
            auto& table = tables_[type_index(site.type)];
            if (!table.empty()) continue;
            table.reserve(bins * width_);
            for (unsigned i = 0; i < bins; ++i) {
                const auto distance = std::sqrt(static_cast<float>(i) / resolution);
                for (const auto t : types) table.push_back(radial_terms(t, site.type, distance));
            }
        }
    }

    void neighbors(Vec position, std::span<const Atom* const> sites, std::vector<Neighbor>& result) const {
        result.clear();
        for (const auto* site : sites) {
            const auto offset = position - site->position;
            const auto squared = dot(offset, offset);
            if (squared >= cutoff_squared) continue;
            const auto bin = squared * resolution;
            const auto lower = static_cast<unsigned>(bin);
            float angular = 0;
            if (squared >= 3.8f && squared <= 17.0f) {
                angular = 1;
                if (dot(site->polar_axis, site->polar_axis) > 0.5f) {
                    const float cosine = dot(site->polar_axis, offset) / std::sqrt(squared);
                    const float alignment = std::clamp((cosine + 0.20f) / 0.90f, 0.0f, 1.0f);
                    angular = 0.25f + 0.75f * alignment * alignment * (3 - 2 * alignment);
                }
            }
            result.push_back({tables_[type_index(site->type)].data() + lower * width_,
                              bin - lower, angular, site->role});
        }
    }

    ScoreTerms terms(unsigned type, std::span<const Neighbor> neighbors) const {
        const auto ligand = chemistry(types_[type]);
        ScoreTerms result{};
        float best_bond = 0, best_match = 0;
        for (const auto& neighbor : neighbors) {
            const auto& a = neighbor.lower[type];
            const auto& b = neighbor.lower[type + width_];
            const auto x = neighbor.fraction;
            for (unsigned j = 0; j < hydrogen_bond; ++j)
                result[j] += a.terms[j] + x * (b.terms[j] - a.terms[j]);
            for (unsigned j = 0; j < a.extra.size(); ++j)
                result[short_range_contact + j] += a.extra[j] + x * (b.extra[j] - a.extra[j]);
            const float bond = neighbor.angular * (a.terms[hydrogen_bond]
                + x * (b.terms[hydrogen_bond] - a.terms[hydrogen_bond]));
            result[hydrogen_bond] += 0.2f * bond;
            best_bond = std::min(best_bond, bond);
            if (neighbor.role == ReceptorRole::backbone_polar) {
                result[backbone_hydrogen_bond] = std::min(result[backbone_hydrogen_bond], bond);
            } else if (neighbor.role == ReceptorRole::aromatic_carbon && ligand.hydrophobic) {
                result[aromatic_packing] += a.terms[dispersion] + x * (b.terms[dispersion] - a.terms[dispersion]);
            }
            best_match = std::max(best_match, a.polar_match + x * (b.polar_match - a.polar_match));
        }
        result[hydrogen_bond] += 0.8f * best_bond;
        // At equal weights the correction converts the additive reward A
        // into C*A/(C+A), with half the additive reward near four contacts.
        const auto saturation = [](float reward) {
            constexpr float half_saturation = 4 * 0.12f;
            return reward * (reward / (half_saturation + reward));
        };
        result[dispersion_saturation] = saturation(-result[dispersion]);
        result[hydrophobic_saturation] = saturation(-result[hydrophobic]);
        if (ligand.donor || ligand.acceptor || ligand.charge != 0) {
            // Contact density is a proxy for exclusion of bulk water. A
            // compatible polar, ionic or metal contact offsets the cost.
            const float density = -result[dispersion] / 0.12f;
            const float matched = std::clamp(std::max(best_match, -best_bond / 1.65f), 0.0f, 1.0f);
            result[ligand.charge == 0 ? polar_burial : charged_burial]
                = (density / (4 + density)) * (1 - matched);
        }
        return result;
    }

private:
    std::size_t width_;
    std::span<const Type> types_;
    std::array<std::vector<Radial>, type_count> tables_;
};

} // namespace

ScoreWeights read_score_weights(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read score weights " + path.string());
    input.imbue(std::locale::classic());
    std::string name;
    if (!(input >> name) || (name != "FDWEIGHTS1" && name != "FDWEIGHTS2" && name != "FDWEIGHTS3"
                            && name != "FDWEIGHTS4")) {
        throw std::runtime_error("expected an FDWEIGHTS1–4 model in " + path.string());
    }
    const bool strain = name != "FDWEIGHTS1";
    const bool extra = name == "FDWEIGHTS3" || name == "FDWEIGHTS4";
    const bool saturation = name == "FDWEIGHTS4";
    ScoreWeights weights{};
    std::array<bool, score_term_count> seen{};
    if (!strain) {
        weights.values[ligand_nonbonded] = weights.values[ligand_torsion] = 1;
        std::fill(seen.begin() + ligand_nonbonded, seen.end(), true);
    }
    if (!extra) std::fill(seen.begin() + short_range_contact, seen.begin() + dispersion_saturation, true);
    if (!saturation) std::fill(seen.begin() + dispersion_saturation, seen.begin() + ligand_nonbonded, true);
    while (input >> name) {
        const auto found = std::ranges::find(score_term_names, name);
        const auto index = static_cast<std::size_t>(found - score_term_names.begin());
        float value{};
        if (index == seen.size() || seen[index] || !(input >> value) || !std::isfinite(value)
            || value < 0 || value > 20) {
            throw std::runtime_error("invalid score coefficient " + name + " in " + path.string());
        }
        seen[index] = true;
        weights.values[index] = value;
    }
    if (input.bad() || std::ranges::find(seen, false) != seen.end() || weights.values[steric] <= 0) {
        throw std::runtime_error("expected every score coefficient and positive steric weight in " + path.string());
    }
    return weights;
}

std::vector<Hotspot> read_hotspots(const std::filesystem::path& path) {
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    std::string token;
    if (!(input >> token) || token != "FDHOTSPOTS1") {
        throw std::runtime_error("expected FDHOTSPOTS1 in " + path.string());
    }
    using Role = HotspotRole;
    constexpr std::array<std::string_view, 4> roles{"acceptor", "donor", "negative", "positive"};
    std::vector<Hotspot> sites;
    while (input >> token) {
        auto role = std::ranges::find(roles, token);
        Hotspot site{};
        auto& p = site.position;
        if (role == roles.end() || sites.size() == 32
            || !(input >> p.x >> p.y >> p.z >> site.width >> site.strength)
            || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)
            || !(site.width >= 0.25f && site.width <= 2.5f)
            || !(site.strength > 0 && site.strength <= 3)) {
            throw std::runtime_error("invalid interaction anchor in " + path.string());
        }
        site.role = static_cast<Role>(role - roles.begin());
        sites.push_back(site);
    }
    if (input.bad() || sites.empty()) throw std::runtime_error("no interaction anchors in " + path.string());
    return sites;
}

std::vector<HydrationSite> read_hydration_sites(const std::filesystem::path& path) {
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    std::string version;
    if (!(input >> version) || version != "FDWATER1") {
        throw std::runtime_error("expected FDWATER1 in " + path.string());
    }
    std::vector<HydrationSite> sites;
    while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
        HydrationSite site{};
        auto& p = site.position;
        if (!(input >> p.x >> p.y >> p.z >> site.occupancy >> site.directions)
            || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)
            || !(site.occupancy > 0.f && site.occupancy < 1.f)
            || site.directions > site.receptor_directions.size() || sites.size() == 32) {
            throw std::runtime_error("invalid hydration site in " + path.string());
        }
        for (auto& direction : std::span(site.receptor_directions).first(site.directions)) {
            if (!(input >> direction.x >> direction.y >> direction.z)
                || !std::isfinite(dot(direction, direction)) || std::abs(dot(direction, direction) - 1.f) > .02f) {
                throw std::runtime_error("invalid hydration anchor direction in " + path.string());
            }
        }
        sites.push_back(site);
    }
    if (input.bad()) throw std::runtime_error("cannot read hydration sites in " + path.string());
    return sites;
}

std::vector<ContactTriplet> read_contact_triplets(const std::filesystem::path& path) {
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    std::string token;
    if (!(input >> token) || token != "FDTRIPLET1") {
        throw std::runtime_error("expected FDTRIPLET1 in " + path.string());
    }
    constexpr std::array<std::string_view, 5> kinds{"donor", "acceptor", "positive", "negative", "hydrophobic"};
    const auto bounded = [](Vec value) {
        return std::abs(value.x) <= 10000.f && std::abs(value.y) <= 10000.f && std::abs(value.z) <= 10000.f;
    };
    std::vector<ContactTriplet> triplets;
    while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
        if (triplets.size() == 64) throw std::runtime_error("too many contact triplets in " + path.string());
        ContactTriplet triplet{};
        for (auto& point : triplet) {
            auto& p = point.position;
            auto& d = point.direction;
            if (!(input >> token >> p.x >> p.y >> p.z >> d.x >> d.y >> d.z) || !bounded(p) || !bounded(d)) {
                throw std::runtime_error("invalid contact point in " + path.string());
            }
            const auto kind = std::ranges::find(kinds, token);
            const float length_squared = dot(d, d);
            if (kind == kinds.end() || (length_squared != 0.f && std::abs(length_squared - 1.f) > .02f)) {
                throw std::runtime_error("invalid contact type or direction in " + path.string());
            }
            point.kind = static_cast<ContactKind>(kind - kinds.begin());
        }
        triplets.push_back(triplet);
    }
    if (input.bad()) throw std::runtime_error("cannot read contact triplets in " + path.string());
    return triplets;
}

void Grid::fill_weighted_grid(std::span<const Type> types, unsigned threads) {
    const Field field(sites_, types);
    std::array<std::array<bool, 4>, type_count> match{};
    for (unsigned i = 0; i < types.size(); ++i) {
        const auto atom = chemistry(types[i]);
        match[i] = {atom.acceptor, atom.donor, atom.charge < 0, atom.charge > 0};
    }
    const auto [nx, ny, nz] = dimensions_;
    constexpr unsigned tile = 8;
    const unsigned tx = (nx + tile - 1) / tile, ty = (ny + tile - 1) / tile, tz = (nz + tile - 1) / tile;
    parallel_for(tx * ty * tz, threads, [&](unsigned job) {
        const unsigned x0 = job % tx * tile, y0 = job / tx % ty * tile, z0 = job / tx / ty * tile;
        const unsigned x1 = std::min<unsigned>(nx, x0 + tile), y1 = std::min<unsigned>(ny, y0 + tile),
                       z1 = std::min<unsigned>(nz, z0 + tile);
        std::vector<const Atom*> sites;
        for (const auto& site : sites_) {
            const Vec p = site.position;
            const Vec nearest{std::clamp(p.x, x0 * spacing_.x, (x1 - 1) * spacing_.x),
                              std::clamp(p.y, y0 * spacing_.y, (y1 - 1) * spacing_.y),
                              std::clamp(p.z, z0 * spacing_.z, (z1 - 1) * spacing_.z)};
            if (dot(p - nearest, p - nearest) < cutoff_squared) sites.push_back(&site);
        }
        if (sites.empty()) return;
        std::vector<Neighbor> neighbors;
        neighbors.reserve(sites.size());
        for (unsigned z = z0; z < z1; ++z) {
            for (unsigned y = y0; y < y1; ++y) {
                for (unsigned x = x0; x < x1; ++x) {
                    const auto index = (static_cast<std::size_t>(z) * ny + y) * nx + x;
                    const Vec point{x * spacing_.x, y * spacing_.y, z * spacing_.z};
                    field.neighbors(point, sites, neighbors);
                    std::array<float, 4> bonus{};
                    for (const auto& anchor : hotspots_) {
                        const auto d = point - anchor.position;
                        const auto fraction = dot(d, d) / (anchor.width * anchor.width);
                        if (fraction >= 9) continue;
                        auto& best = bonus[static_cast<unsigned>(anchor.role)];
                        best = std::max(best, anchor.strength * (std::exp(-fraction) - std::exp(-9.0f)));
                    }
                    for (unsigned i = 0; i < types.size(); ++i) {
                        const auto terms = field.terms(i, neighbors);
                        float score = 0;
                        for (unsigned j = 0; j < receptor_term_count; ++j) score += terms[j] * weights_->values[j];
                        if (!hotspots_.empty()) {
                            float strongest = 0;
                            for (unsigned j = 0; j < bonus.size(); ++j)
                                if (match[i][j]) strongest = std::max(strongest, bonus[j]);
                            score -= strongest;
                        }
                        values_[type_index(types[i])][index] = score;
                    }
                }
            }
        }
    });
}

std::vector<ScoreTerms> Grid::pose_terms(const Ligand& ligand, std::span<const Vec> coordinates) const {
    const auto heavy = ligand.heavy_atoms.size();
    if (!heavy || coordinates.size() % heavy) throw std::runtime_error("incomplete heavy-atom pose coordinates");
    std::array<unsigned, type_count> slots{};
    slots.fill(type_count);
    std::vector<Type> types;
    for (const auto atom : ligand.heavy_atoms) {
        const auto t = ligand.atoms[atom].type;
        if (slots[type_index(t)] == type_count) {
            slots[type_index(t)] = static_cast<unsigned>(types.size());
            types.push_back(t);
        }
    }
    const Field field(sites_, types);
    std::vector<const Atom*> sites;
    for (const auto& site : sites_) sites.push_back(&site);
    std::unordered_map<std::size_t, ScoreTerms> corners;
    std::vector<Neighbor> neighbors;
    const auto [nx, ny, nz] = dimensions_;
    const auto axis = [](float v, float minimum, float maximum, float inv_step, int count) {
        const auto at = (std::clamp(v, minimum, maximum) - minimum) * inv_step;
        const auto i = std::min(static_cast<int>(at), count - 2);
        return std::pair{i, std::min(at - i, 1.0f)};
    };
    std::vector<ScoreTerms> results(coordinates.size() / heavy);
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
        const auto p = coordinates[i];
        const auto t = slots[type_index(ligand.atoms[ligand.heavy_atoms[i % heavy]].type)];
        const auto [x, fx] = axis(p.x, minimum_.x, maximum_.x, inverse_spacing_.x, nx);
        const auto [y, fy] = axis(p.y, minimum_.y, maximum_.y, inverse_spacing_.y, ny);
        const auto [z, fz] = axis(p.z, minimum_.z, maximum_.z, inverse_spacing_.z, nz);
        for (int dz : {0, 1}) for (int dy : {0, 1}) for (int dx : {0, 1}) {
            const float weight = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
            if (weight == 0) continue;
            const std::size_t cell = (static_cast<std::size_t>(z + dz) * ny + y + dy) * nx + x + dx;
            auto [found, inserted] = corners.try_emplace(cell * types.size() + t);
            if (inserted) {
                field.neighbors({(x + dx) * spacing_.x, (y + dy) * spacing_.y, (z + dz) * spacing_.z},
                                sites, neighbors);
                found->second = field.terms(t, neighbors);
            }
            for (unsigned j = 0; j < receptor_term_count; ++j) results[i / heavy][j] += weight * found->second[j];
        }
    }
    std::vector<unsigned> heavy_slot(ligand.atoms.size());
    for (unsigned i = 0; i < heavy; ++i) heavy_slot[ligand.heavy_atoms[i]] = i;
    std::vector<float> ideal_torsions;
    ideal_torsions.reserve(ligand.torsions.size());
    for (const auto& t : ligand.torsions) {
        const auto ideal = [&](unsigned atom) { return ligand.atoms[atom].position; };
        ideal_torsions.push_back(bond_dihedral(ideal(t.parent_atom), ideal(t.child_atom),
                                              ideal(t.parent_reference), ideal(t.child_reference)));
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto points = coordinates.subspan(i * heavy, heavy);
        const auto repulsion = [&](std::span<const ClashPair> pairs, float contact) {
            float sum = 0;
            for (const auto& pair : pairs) {
                const auto d = points[heavy_slot[pair.first]] - points[heavy_slot[pair.second]];
                const auto squared = dot(d, d);
                if (squared >= contact * contact * pair.cutoff_squared) continue;
                const float overlap = contact * pair.radius_sum - std::sqrt(squared + 1e-8f);
                sum += 5 * overlap * overlap;
            }
            return sum;
        };
        results[i][ligand_nonbonded] = repulsion(ligand.clash_pairs, nonbonded_contact);
        results[i][ligand_one_four] = repulsion(ligand.one_four_pairs, one_four_contact);
        for (std::size_t j = 0; j < ligand.torsions.size(); ++j) {
            const auto& t = ligand.torsions[j];
            const auto point = [&](unsigned atom) { return points[heavy_slot[atom]]; };
            const float angle = bond_dihedral(point(t.parent_atom), point(t.child_atom),
                                              point(t.parent_reference), point(t.child_reference));
            const float phase = t.periodicity * (angle - ideal_torsions[j] - t.preference);
            results[i][ligand_torsion] += 0.1f * (1 - std::cos(phase));
        }
    }
    return results;
}

} // namespace dock
