#include "pose_contacts.hpp"

#include <bit>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace dock {
namespace {

enum Pair : unsigned {
    all_pairs, ligand_donor, ligand_acceptor, backbone_hbond, salt_pair, charge_pair,
    nonpolar_pair, aromatic_pair, aromatic_backbone, metal_pair, pair_count
};
constexpr std::array<double, 5> centers{2.2, 2.8, 3.4, 4.3, 5.5};

enum Contact : unsigned {
    polar_mass, ligand_axis_mass, receptor_axis_mass, ligand_forward_mass, receptor_forward_mass,
    joint_forward_mass, ligand_bad_angles, receptor_bad_angles, ligand_satisfied,
    receptor_satisfied, ligand_unsatisfied, receptor_unsatisfied, clash_count, clash_overlap,
    maximum_clash, metal_contact, nonpolar_contact, salt_contact, repulsive_contact, ligand_coverage,
    hydrophobic_coverage, polar_coverage, receptor_coverage, density_mean, density_sd, density_max,
    nearest_mean, nearest_min, vector_cancellation, zero_contacts, close_contact, contact_count
};

struct Description {
    Chemistry chemistry;
    bool aromatic, metal, backbone{}, axis{};

    bool polar() const {
        return chemistry.donor || chemistry.acceptor || chemistry.charge != 0;
    }
};

Description describe(Type type, bool aromatic) {
    return {chemistry(type), aromatic, type == Type::metal};
}

struct PairProperties {
    float radius;
    float charge;
    unsigned groups;
};

static_assert(pair_count <= std::numeric_limits<unsigned>::digits);
constexpr unsigned receptor_classes = type_count * 3;
constexpr unsigned ligand_classes = type_count * 2;
using ContactLookup = std::array<std::array<PairProperties, receptor_classes>, ligand_classes>;

const ContactLookup& chemical_pairs() {
    static const auto lookup = [] {
        ContactLookup table{};
        for (unsigned i = 0; i < ligand_classes; ++i) {
            const auto left = describe(static_cast<Type>(i / 2), i % 2 != 0);
            for (unsigned j = 0; j < receptor_classes; ++j) {
                const auto right = describe(static_cast<Type>(j / 3), j % 3 == 2);
                const bool donor = left.chemistry.donor && right.chemistry.acceptor;
                const bool acceptor = left.chemistry.acceptor && right.chemistry.donor;
                const bool backbone = j % 3 == 1;
                const float charge = left.chemistry.charge * right.chemistry.charge;
                const std::array<bool, pair_count> groups{
                    true, donor, acceptor, (donor || acceptor) && backbone, charge < 0, charge > 0,
                    left.chemistry.hydrophobic && right.chemistry.hydrophobic,
                    left.aromatic && right.aromatic, left.aromatic && backbone,
                    right.metal && left.chemistry.acceptor,
                };
                unsigned flags = 0;
                for (unsigned k = 0; k < pair_count; ++k) if (groups[k]) flags |= 1u << k;
                table[i][j] = {left.chemistry.radius + right.chemistry.radius, charge, flags};
            }
        }
        return table;
    }();
    return lookup;
}

double bell(double distance, double width) {
    const double scaled = distance / width;
    return std::exp(-scaled * scaled);
}

double smooth(double fraction) {
    const double value = std::clamp(fraction, 0.0, 1.0);
    return value * value * (3 - 2 * value);
}

double saturation(double mass) {
    return -std::expm1(-mass);
}

std::vector<Vec> ligand_axes(const Ligand& ligand, std::span<const Vec> xyz,
                            std::span<const std::size_t> heavy_slots) {
    std::vector<Vec> axes(xyz.size());
    const auto absent = xyz.size();
    for (const auto& neighborhood : ligand.polar_neighbors) {
        const auto current = heavy_slots[neighborhood.atom];
        if (current == absent) continue;
        Vec sum{};
        for (unsigned i = 0; i < neighborhood.count; ++i) {
            const auto other = heavy_slots[neighborhood.neighbors[i]];
            if (other == absent) continue;
            const auto difference = xyz[current] - xyz[other];
            const auto norm = length(difference);
            if (norm > 1e-5f) sum += difference * (1 / norm);
        }
        const auto norm = length(sum);
        if (norm > 0.1f) axes[current] = sum * (1 / norm);
    }
    return axes;
}

struct Features {
    std::array<std::array<double, centers.size()>, pair_count> distance{};
    std::array<double, contact_count> contact{};
};

class NeighborCache {
public:
    const std::vector<std::size_t>& get(Vec position, std::span<const Atom> receptor) {
        const auto x = cell(position.x);
        const auto y = cell(position.y);
        const auto z = cell(position.z);
        const auto key = (static_cast<std::uint64_t>(x + cell_limit) << 40)
                       | (static_cast<std::uint64_t>(y + cell_limit) << 20)
                       | static_cast<std::uint64_t>(z + cell_limit);
        auto [entry, inserted] = entries.try_emplace(key);
        if (inserted) {
            const Vec center{midpoint(x), midpoint(y), midpoint(z)};
            // Expand the 8 Å contact radius by the half-diagonal of a 3 Å cell.
            constexpr float radius_squared = 113.f;
            for (std::size_t j = 0; j < receptor.size(); ++j) {
                const auto displacement = receptor[j].position - center;
                if (dot(displacement, displacement) < radius_squared) entry->second.push_back(j);
            }
        }
        return entry->second;
    }

private:
    static constexpr std::int32_t cell_limit = 1 << 19;

    static std::int32_t cell(float coordinate) {
        const auto index = std::floor(coordinate / 3.f);
        if (!std::isfinite(index) || index <= -cell_limit || index >= cell_limit)
            throw std::invalid_argument("pose contact coordinate is outside the supported range");
        return static_cast<std::int32_t>(index);
    }

    static float midpoint(std::int32_t index) {
        return static_cast<float>(3 * index + 1.5);
    }

    std::unordered_map<std::uint64_t, std::vector<std::size_t>> entries;
};

Features extract(NeighborCache& neighbors, std::span<const Atom> receptor, const Ligand& ligand,
                 std::span<const Description> rec, std::span<const Description> query,
                 std::span<const Vec> xyz, std::span<const std::size_t> heavy_slots,
                 std::span<const unsigned> receptor_classes, std::span<const unsigned> ligand_classes) {
    Features features;
    auto& result = features.contact;
    const auto axes = ligand_axes(ligand, xyz, heavy_slots);
    const auto& chemistry = chemical_pairs();
    std::vector<double> rec_density(receptor.size());
    std::vector<double> rec_satisfaction(receptor.size());
    double density_total = 0, density_squared = 0, enclosure_count = 0;
    unsigned polar_count = 0, hydrophobic_count = 0;
    result[nearest_min] = 8.0;

    for (std::size_t i = 0; i < xyz.size(); ++i) {
        const auto& left = query[i];
        const auto& lookup = chemistry[ligand_classes[i]];
        const bool left_axis = dot(axes[i], axes[i]) > 0.5f;
        Vec direction_sum{};
        double density = 0, satisfaction_mass = 0, nearest = 8.0;
        for (const auto j : neighbors.get(xyz[i], receptor)) {
            const Vec displacement = receptor[j].position - xyz[i];
            const double distance_squared = dot(displacement, displacement);
            if (distance_squared >= 64) continue;
            const auto& right = rec[j];
            const auto distance = std::sqrt(distance_squared);
            const auto direction = displacement * static_cast<float>(1.0 / std::max(distance, 1e-8));
            const double taper = smooth(8.0 - distance);
            const auto& pair = lookup[receptor_classes[j]];
            const auto is = [&](Pair group) { return (pair.groups & (1u << group)) != 0; };
            const bool complementary = is(ligand_donor) || is(ligand_acceptor);
            const double charge = pair.charge;
            const bool nonpolar = is(nonpolar_pair);
            const bool metal = is(metal_pair);
            std::array<double, centers.size()> weights;
            for (unsigned k = 0; k < centers.size(); ++k)
                weights[k] = taper * bell(distance - centers[k], 0.46);
            const auto accumulate = [&](Pair group) {
                auto& destination = features.distance[group];
                for (unsigned k = 0; k < centers.size(); ++k) destination[k] += weights[k];
            };
            for (unsigned groups = pair.groups; groups; groups &= groups - 1)
                accumulate(static_cast<Pair>(std::countr_zero(groups)));


            const double mass = taper * bell(distance - 3.8, 1.35);
            density += mass;
            rec_density[j] += mass;
            direction_sum += direction * static_cast<float>(mass);
            nearest = std::min(nearest, distance);
            result[close_contact] += taper * bell(distance - 2.65, 0.65);
            const auto overlap = std::max(
                0.0, static_cast<double>(pair.radius)
                     - distance - (metal ? 0.80 : 0.24));
            result[clash_count] += overlap > 0;
            result[clash_overlap] += overlap * overlap;
            result[maximum_clash] = std::max(result[maximum_clash], overlap);

            double polar_quality = 0;
            if (complementary) {
                const double close = taper * bell(distance - 2.9, 0.55);
                const bool right_axis = right.axis;
                const double lig_cos = dot(axes[i], direction);
                const double rec_cos = -dot(receptor[j].polar_axis, direction);
                const double lig_forward = smooth((lig_cos + 0.15) / 0.95);
                const double rec_forward = smooth((rec_cos + 0.15) / 0.95);
                result[polar_mass] += close;
                result[ligand_axis_mass] += left_axis ? close : 0;
                result[receptor_axis_mass] += right_axis ? close : 0;
                result[ligand_forward_mass] += left_axis ? close * lig_forward : 0;
                result[receptor_forward_mass] += right_axis ? close * rec_forward : 0;
                result[joint_forward_mass] += left_axis && right_axis ? close * lig_forward * rec_forward : 0;
                result[ligand_bad_angles] += distance <= 3.6 && left_axis && lig_cos < 0;
                result[receptor_bad_angles] += distance <= 3.6 && right_axis && rec_cos < 0;
                polar_quality = close * (left_axis ? lig_forward : 1.0) * (right_axis ? rec_forward : 1.0);
            }
            if (metal) {
                const double quality = taper * bell(distance - 2.15, 0.40);
                result[metal_contact] += quality;
                polar_quality = std::max(polar_quality, quality);
            }
            if (charge != 0) {
                const double quality = taper * bell(distance - 3.1, 0.80) * std::abs(charge);
                result[charge < 0 ? salt_contact : repulsive_contact] += quality;
                if (charge < 0) polar_quality = std::max(polar_quality, quality);
            }
            if (nonpolar) result[nonpolar_contact] += mass;
            satisfaction_mass += polar_quality;
            rec_satisfaction[j] += polar_quality;
        }

        const auto coverage = saturation(density);
        result[ligand_coverage] += coverage;
        if (left.polar()) {
            ++polar_count;
            const auto satisfaction = saturation(satisfaction_mass);
            result[polar_coverage] += coverage;
            result[ligand_satisfied] += satisfaction;
            result[ligand_unsatisfied] += coverage * (1 - satisfaction);
        }
        if (left.chemistry.hydrophobic) {
            ++hydrophobic_count;
            result[hydrophobic_coverage] += coverage;
        }
        density_total += density;
        density_squared += density * density;
        result[density_max] = std::max(result[density_max], density);
        result[nearest_mean] += nearest;
        result[nearest_min] = std::min(result[nearest_min], nearest);
        if (density > 1e-5) {
            result[vector_cancellation] += std::clamp(1 - length(direction_sum) / density, 0.0, 1.0);
            ++enclosure_count;
        } else {
            ++result[zero_contacts];
        }
    }

    for (std::size_t j = 0; j < receptor.size(); ++j) {
        if (rec_density[j] == 0 && rec_satisfaction[j] == 0) continue;
        const auto coverage = saturation(rec_density[j]);
        result[receptor_coverage] += coverage;
        if (rec[j].polar()) {
            const auto satisfied = saturation(rec_satisfaction[j]);
            result[receptor_satisfied] += satisfied;
            result[receptor_unsatisfied] += coverage * (1 - satisfied);
        }
    }
    result[ligand_coverage] /= xyz.size();
    result[hydrophobic_coverage] /= std::max(hydrophobic_count, 1u);
    result[polar_coverage] /= std::max(polar_count, 1u);
    result[ligand_satisfied] /= std::max(polar_count, 1u);
    result[ligand_unsatisfied] /= std::max(polar_count, 1u);
    result[density_mean] = density_total / xyz.size();
    result[density_sd] = std::sqrt(std::max(0.0, density_squared / xyz.size()
            - result[density_mean] * result[density_mean]));
    result[nearest_mean] /= xyz.size();
    result[zero_contacts] /= xyz.size();
    result[vector_cancellation] /= std::max(enclosure_count, 1.0);
    return features;
}

} // namespace

std::vector<std::array<float, 81>> pose_contacts(std::span<const Atom> receptor,
                                                const Ligand& ligand,
                                                std::span<const Result> candidates) {
    static_assert(pair_count * centers.size() + contact_count == 81);
    if (candidates.empty()) return {};
    if (ligand.heavy_atoms.empty()) throw std::invalid_argument("pose contacts require a heavy-atom ligand");

    std::vector<Description> receptor_types;
    receptor_types.reserve(receptor.size());
    std::vector<unsigned> receptor_codes;
    receptor_codes.reserve(receptor.size());
    for (const auto& site : receptor) {
        const auto role = site.role == ReceptorRole::backbone_polar ? 1u :
                          site.role == ReceptorRole::aromatic_carbon ? 2u : 0u;
        receptor_codes.push_back(3 * type_index(site.type) + role);
        auto type = describe(site.type, site.role == ReceptorRole::aromatic_carbon);
        type.backbone = site.role == ReceptorRole::backbone_polar;
        type.axis = dot(site.polar_axis, site.polar_axis) > 0.5f;
        receptor_types.push_back(type);
    }

    std::vector<Description> ligand_types;
    ligand_types.reserve(ligand.heavy_atoms.size());
    std::vector<unsigned> ligand_codes;
    ligand_codes.reserve(ligand.heavy_atoms.size());
    std::vector<std::size_t> heavy_slots(ligand.atoms.size(), ligand.heavy_atoms.size());
    for (std::size_t i = 0; i < ligand.heavy_atoms.size(); ++i) {
        const auto atom = ligand.heavy_atoms[i];
        ligand_types.push_back(describe(ligand.atoms.at(atom).type, ligand.aromatic.at(atom)));
        ligand_codes.push_back(2 * type_index(ligand.atoms[atom].type) + ligand.aromatic[atom]);
        heavy_slots[atom] = i;
    }

    NeighborCache neighbors;
    std::vector<Vec> heavy_coordinates(ligand.heavy_atoms.size());
    std::vector<std::array<float, 81>> rows;
    rows.reserve(candidates.size());
    for (const auto& pose : candidates) {
        if (pose.coordinates.size() != ligand.atoms.size())
            throw std::invalid_argument("pose contacts require coordinates in native ligand atom order");
        for (std::size_t i = 0; i < heavy_coordinates.size(); ++i) {
            heavy_coordinates[i] = pose.coordinates[ligand.heavy_atoms[i]];
        }
        const auto features = extract(neighbors, receptor, ligand, receptor_types, ligand_types,
                                      heavy_coordinates, heavy_slots, receptor_codes, ligand_codes);
        std::array<float, 81> row;
        auto output = row.begin();
        for (const auto& group : features.distance) output = std::copy(group.begin(), group.end(), output);
        std::copy(features.contact.begin(), features.contact.end(), output);
        rows.push_back(row);
    }
    return rows;
}

} // namespace dock
