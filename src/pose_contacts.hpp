#pragma once

#include "dock.hpp"

namespace dock {

// Candidates use the full native ligand atom order. Rows follow candidate
// order, with 50 distance features and 31 contact and packing features in the
// fitted model's order.
std::vector<std::array<float, 81>> pose_contacts(std::span<const Atom> receptor,
                                                const Ligand& ligand,
                                                std::span<const Result> candidates);

} // namespace dock
