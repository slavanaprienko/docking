#include "pose_contacts.hpp"
#include "pose_ranker.hpp"
#include "chemistry.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using dock::Atom;
using dock::Ligand;
using dock::ReceptorRole;
using dock::Result;
using dock::Type;
using dock::Vec;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_protonation() {
    using dock::Bond;
    using dock::ChemicalAtom;
    using dock::LigandProtonation;
    constexpr auto supplied = LigandProtonation::supplied;
    const auto carbon = ChemicalAtom{{0, 0, 0}, "C1", "C", "LIG"};
    const std::array amine{
        carbon, ChemicalAtom{{1.4f, 0, 0}, "N1", "N", "LIG"},
        ChemicalAtom{{1.9f, .8f, 0}, "H1", "H", "LIG"},
        ChemicalAtom{{1.9f, -.8f, 0}, "H2", "H", "LIG"},
    };
    const std::array bonds{Bond{0, 1, 1, false}, Bond{1, 2, 1, false}, Bond{1, 3, 1, false}};
    const auto inferred = dock::prepare_ligand("amine", amine, bonds);
    const auto neutral = dock::prepare_ligand("amine", amine, bonds, supplied);
    require(inferred.atoms[1].type == Type::positive_nitrogen, "default amine rule changed");
    require(neutral.atoms[1].type == Type::nitrogen_both, "neutral amine lost its lone pair");
    auto oxygens = std::array{
        carbon, ChemicalAtom{{1.25f, 0, 0}, "O1", "O", "LIG", -1},
        ChemicalAtom{{-.6f, 1.1f, 0}, "O2", "O", "LIG"},
    };
    auto resonance = std::array{Bond{0, 1, 1, false}, Bond{0, 2, 2, false}};
    for (int i = 0; i < 2; ++i) {
        const auto ion = dock::prepare_ligand("carboxylate", oxygens, resonance, supplied);
        require(ion.atoms[1].type == Type::carboxylate_oxygen && ion.atoms[2].type == ion.atoms[1].type,
                "carboxylate resonance changed the terminal oxygen types");
        std::swap(oxygens[1].charge, oxygens[2].charge);
        std::swap(resonance[0].order, resonance[1].order);
    }
    oxygens[0].element = "N";
    oxygens[0].charge = 1;
    const auto nitro = dock::prepare_ligand("nitro", oxygens, resonance, supplied);
    require(nitro.atoms[0].type == Type::nitrogen && nitro.atoms[1].type == Type::oxygen_acceptor
            && nitro.atoms[2].type == Type::oxygen_acceptor, "nitro group received ionic types");

    const std::array nitrogens{
        carbon, ChemicalAtom{{1.3f, 0, 0}, "N1", "N", "LIG"},
        ChemicalAtom{{-.65f, 1.1f, 0}, "N2", "N", "LIG", 1},
        ChemicalAtom{{-.65f, -1.1f, 0}, "N3", "N", "LIG"},
        ChemicalAtom{{1.7f, .8f, 0}, "H1", "H", "LIG"},
    };
    const std::array links{resonance[0], resonance[1], Bond{0, 3, 1, false}, Bond{1, 4, 1, false}};
    const auto ion = dock::prepare_ligand("guanidinium", nitrogens, links, supplied);
    float total = 0;
    for (unsigned i = 1; i <= 3; ++i) {
        const auto type = dock::chemistry(ion.atoms[i].type);
        total += type.charge;
        require(!type.acceptor && type.donor == (i == 1), "cation donor needs a hydrogen");
    }
    require(std::abs(total - .65f) < 1e-6f, "guanidinium multiplied the group charge");
}

void check_orientation(const dock::PoseRanker& selector) {
    const std::array receptor{
        Atom{{2.77f, .24f, -.23f}, Type::oxygen_acceptor, 0, {-1, 0, 0}, ReceptorRole::backbone_polar},
        Atom{{-.6f, 3.68f, .61f}, Type::carbon, 0, {}, ReceptorRole::aromatic_carbon},
        Atom{{-2.81f, -1.07f, 1.78f}, Type::metal, 0},
        Atom{{-.38f, -2.74f, .24f}, Type::positive_nitrogen, 0, {0, 1, 0}},
    };
    Ligand ligand{};
    ligand.atoms = {{{0, 0, 0}, Type::nitrogen_donor, 0},
                   {{.87f, .36f, 0}, Type::hydrogen, 0},
                   {{-1.1f, .27f, 0}, Type::carbon, 0},
                   {{-.63f, -1.2f, .71f}, Type::negative_oxygen, 0}};
    ligand.aromatic = {false, false, true, false};
    ligand.heavy_atoms = {0, 2, 3};
    ligand.polar_neighbors = {{0, {1, 2, 0}, 2}, {3, {2, 0, 0}, 1}};

    Result pose{0.f, {}};
    for (const auto& atom : ligand.atoms) pose.coordinates.push_back(atom.position);
    auto distant = pose;
    for (auto& position : distant.coordinates) position += Vec{80, -80, 80};
    const std::array candidates{pose, distant};
    const auto expected = dock::pose_contacts(receptor, ligand, candidates);
    require(expected.size() == 2, "contact rows did not retain candidate order");
    require(expected[0][37] > 0 && expected[0][50] > 0, "expected aromatic and polar contacts");
    require(expected[1][37] == 0 && expected[1][50] == 0, "distant pose has contacts");
    require(dock::pose_contacts(receptor, ligand, {}).empty(), "empty candidate set has rows");
    require(selector.rank(receptor, ligand, {}, 9).indices.empty(), "empty search has ranks");
    require(selector.rank(receptor, ligand, candidates, 0).indices.empty(), "zero requested modes");

    // Hydrogen-only changes must not create duplicate placements for ranking.
    auto duplicate = pose;
    duplicate.coordinates[0].x = -0.f;
    duplicate.coordinates[1].x += .15f;
    const std::array pool{pose, duplicate, distant};
    const auto ranking = selector.rank(receptor, ligand, pool, 9);
    require(ranking.indices.size() == 2 && ranking.indices[0] != ranking.indices[1] &&
            ranking.indices[0] + ranking.indices[1] == 2, "indices did not preserve first occurrences");
    const auto one = selector.rank(receptor, ligand, pool, 1);
    require(one.indices.size() == 1 && one.indices.front() == ranking.indices.front(),
            "first rank varies with the requested list length");
    const auto features = dock::pose_features(receptor, ligand, pool);
    require(features.size() == 3 && features[0] == features[1] && features[2] != features[0],
            "duplicate feature rows do not match the returned pose indices");
    for (const auto& values : {ranking.evidence, ranking.preference}) {
        require(values.size() == 3 && values[0] == values[1], "duplicate prediction trace mismatch");
        for (float value : values) require(std::isfinite(value), "nonfinite rank trace");
    }
    const auto singleton = selector.rank(receptor, ligand, std::span(&pose, 1), 9);
    require(singleton.indices == std::vector<unsigned>{0} && singleton.evidence[0] == 0 &&
            singleton.preference[0] == 0, "single pose normalization failed");

    const auto rotation = dock::Quaternion::axis_angle({.26726124f, .53452248f, .80178373f}, .67f);
    const Vec shift{8.25f, -5.75f, 3.125f};
    auto moved_receptor = receptor;
    for (auto& atom : moved_receptor) {
        atom.position = rotation.rotate(atom.position) + shift;
        atom.polar_axis = rotation.rotate(atom.polar_axis);
    }
    auto moved_candidates = candidates;
    for (auto& candidate : moved_candidates) {
        for (auto& position : candidate.coordinates) position = rotation.rotate(position) + shift;
    }
    const auto moved = dock::pose_contacts(moved_receptor, ligand, moved_candidates);
    for (std::size_t row = 0; row < expected.size(); ++row) {
        for (std::size_t col = 0; col < expected[row].size(); ++col) {
            const auto value = expected[row][col];
            require(std::abs(moved[row][col] - value) < 2e-5f * (1 + std::abs(value)),
                    "pose contact feature changed under rigid transform");
        }
    }
    pose.coordinates.pop_back();
    try {
        dock::pose_contacts(receptor, ligand, std::span(&pose, 1));
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("pose contacts accepted mismatched native atom count");
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected the path to a pose ranker");
        check_protonation();
        check_orientation(dock::PoseRanker(argv[1]));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
