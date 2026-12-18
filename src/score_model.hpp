#pragma once

#include <array>
#include <filesystem>
#include <string_view>

namespace dock {

enum ScoreTerm : unsigned {
    steric, dispersion, hydrophobic, metal_coordination, salt_attraction, charge_repulsion,
    hydrogen_bond, backbone_hydrogen_bond, aromatic_packing, polar_burial, charged_burial,
    short_range_contact, long_range_contact, hydrophobic_plateau,
    dispersion_saturation, hydrophobic_saturation,
    ligand_nonbonded, ligand_torsion, ligand_one_four,
    score_term_count
};

inline constexpr std::array<std::string_view, score_term_count> score_term_names{
    "steric", "dispersion", "hydrophobic", "metal_coordination", "salt_attraction", "charge_repulsion",
    "hydrogen_bond", "backbone_hydrogen_bond", "aromatic_packing", "polar_burial", "charged_burial",
    "short_range_contact", "long_range_contact", "hydrophobic_plateau",
    "dispersion_saturation", "hydrophobic_saturation",
    "ligand_nonbonded", "ligand_torsion", "ligand_one_four"
};
inline constexpr auto receptor_term_count = static_cast<unsigned>(ligand_nonbonded);

using ScoreTerms = std::array<float, score_term_count>;

struct ScoreWeights {
    ScoreTerms values;
};

struct StrainWeights {
    float nonbonded = 1, torsion = 1, one_four = 0;
};

ScoreWeights read_score_weights(const std::filesystem::path& path);

} // namespace dock
