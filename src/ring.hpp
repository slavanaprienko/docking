#pragma once

#include "chemistry.hpp"

namespace dock {

// Additional atom coordinates in input order, excluding the original geometry.
std::vector<std::vector<Vec>> ring_alternates(std::span<const ChemicalAtom> atoms,
                                               std::span<const Bond> bonds);

} // namespace dock
