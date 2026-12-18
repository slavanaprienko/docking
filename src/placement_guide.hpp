#pragma once

#include "dock.hpp"

namespace dock {

struct PlacementGuide {
    std::vector<std::array<double, 3>> points;
    std::vector<std::vector<unsigned>> correspondences;
    bool use_reference_torsions{};
};

std::vector<Result> search_guided(const Grid& grid, Box box, const Ligand& ligand,
                                  const SearchOptions& options, const PlacementGuide& guide,
                                  std::vector<Result>* candidates = nullptr);

}
