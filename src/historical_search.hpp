#pragma once

#include "dock.hpp"

namespace dock {

inline constexpr unsigned historical_mapping_limit = 8;
inline constexpr unsigned historical_start_limit = 96;
inline constexpr unsigned historical_min_mapped = 6;
inline constexpr unsigned historical_stage_count = 3;

struct HistoricalTarget {
    unsigned atom;
    Vec reference;
};

struct HistoricalMapping {
    std::vector<HistoricalTarget> targets;
    unsigned starts;
};

enum class HistoricalArms : std::uint32_t { free = 1, release = 2, both = 3 };

struct HistoricalCandidate {
    Result pose;
    unsigned stage;
};

struct HistoricalCandidates {
    unsigned starts{};
    std::vector<HistoricalCandidate> free, release;
};

// Mappings use native heavy atom indices and donor coordinates in the receptor
// frame. Every returned geometry is rescored without positional restraints.
void validate_historical_mappings(const Ligand& ligand, std::span<const HistoricalMapping> mappings);
HistoricalCandidates search_historical(const Grid& grid, const Ligand& ligand,
                                       const SearchOptions& options, std::span<const HistoricalMapping> mappings,
                                       HistoricalArms arms);

} // namespace dock
