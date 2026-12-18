#pragma once

#include <array>
#include <span>
#include <vector>

namespace dock {

struct Bond;
struct Ligand;
struct Result;

struct HydrogenRotor {
    unsigned center, anchor;
    std::array<unsigned, 3> hydrogens;
};

std::vector<HydrogenRotor> hydrogen_rotors(const Ligand& ligand, std::span<const Bond> bonds);

// Output-only correction. Scores, pose order, and heavy atoms are untouched.
void relax_hydrogens(const Ligand& ligand, std::span<const HydrogenRotor> rotors,
                     std::span<Result> poses);

} // namespace dock
