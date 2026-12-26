// Write native candidate poses and optional ranking data without reference inputs.
#include "archive_worker.hpp"
#include "historical_search.hpp"
#include "pair_field.hpp"
#include "placement_guide.hpp"
#include "undertow.hpp"
#include "pose_ranker.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <concepts>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace {

constexpr std::string_view usage =
    "usage: docking-pose-archive --receptor FILE --ligand FILE --center X Y Z --size X Y Z "
    "[--chain ID] [--search-budget full|half|quarter|eighth|sixteenth|thirtysecond] [--seed N] [--threads N] [--fragment-beam] [--pose-ranker FDPOSE1 | --training] "
    "[--pair-field FDPAIR1 | --undertow FILE] [--pair-strength N] [--spacing A] [--proposals FILE] "
    "[--historical-guide FDHMAP1 --historical-output FDHIST1 [--historical-arms both|free|release]]\n"
    "       docking-pose-archive --worker --receptor FILE --center X Y Z --size X Y Z "
    "[--chain ID] [--search-budget full|half|quarter|eighth|sixteenth|thirtysecond] [--threads N] [--fragment-beam] --pose-ranker FDPOSE1";
constexpr unsigned mode_limit = 24;
constexpr std::uint32_t ranked_flag = 1, training_flag = 2;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Options {
    std::filesystem::path receptor, ligand, ranker, proposals;
    std::filesystem::path historical_guide, historical_output, site_field, pair_field;
    float site_strength = 1.6f;
    float pair_strength = 1.0f;
    float spacing = 0.375f;
    bool undertow = false;
    bool site_extra = false;
    bool pocket_triplets = false;
    bool fragment_beam = false;
    std::string chain;
    std::optional<dock::Vec> center, size;
    std::uint64_t seed = 1;
    unsigned threads = 1;
    unsigned divisor = 1;
    bool training = false;
    bool worker = false;
    dock::HistoricalArms historical_arms = dock::HistoricalArms::both;
};

float coordinate(const char* text) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end || !std::isfinite(value) || std::abs(value) > 10000)
        throw std::runtime_error("box coordinates must be finite and within 10000 angstroms");
    return value;
}

Options parse(int argc, char** argv) {
    Options options;
    std::unordered_set<std::string_view> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name(argv[i]);
        if (!seen.insert(name).second) throw std::runtime_error("repeated option " + std::string(name));
        const auto value = [&] {
            if (++i >= argc) throw std::runtime_error("missing value for " + std::string(name));
            return argv[i];
        };
        const auto vector = [&] { return dock::Vec{coordinate(value()), coordinate(value()), coordinate(value())}; };
        if (name == "--receptor") options.receptor = value();
        else if (name == "--ligand") options.ligand = value();
        else if (name == "--center") options.center = vector();
        else if (name == "--size") options.size = vector();
        else if (name == "--search-budget") {
            const std::string_view budget(value());
            if (budget == "half") options.divisor = 2;
            else if (budget == "quarter") options.divisor = 4;
            else if (budget == "eighth") options.divisor = 8;
            else if (budget == "sixteenth") options.divisor = 16;
            else if (budget == "thirtysecond") options.divisor = 32;
            else if (budget != "full") throw std::runtime_error("Unknown search budget");
        }
        else if (name == "--chain") options.chain = value();
        else if (name == "--proposals") {
            options.proposals = value();
            if (options.proposals.empty()) throw std::runtime_error("empty proposals path");
        }
        else if (name == "--site-field") options.site_field = value();
        else if (name == "--site-strength") options.site_strength = coordinate(value());
        else if (name == "--site-extra") options.site_extra = true;
        else if (name == "--pair-field" || name == "--undertow") {
            if (!options.pair_field.empty()) throw std::runtime_error("provide only one search field");
            options.undertow = name == "--undertow";
            options.pair_field = value();
            if (options.pair_field.empty()) throw std::runtime_error("--pair-field requires a file");
        }
        else if (name == "--pair-strength") options.pair_strength = coordinate(value());
        else if (name == "--pocket-triplets") options.pocket_triplets = true;
        else if (name == "--fragment-beam") options.fragment_beam = true;
        else if (name == "--spacing") {
            options.spacing = coordinate(value());
            if (options.spacing < 0.25f || options.spacing > 1.0f)
                throw std::runtime_error("--spacing must be between 0.25 and 1.0 angstroms");
        }
        else if (name == "--historical-guide") options.historical_guide = value();
        else if (name == "--historical-output") options.historical_output = value();
        else if (name == "--historical-arms") {
            const std::string_view arms(value());
            if (arms == "free") options.historical_arms = dock::HistoricalArms::free;
            else if (arms == "release") options.historical_arms = dock::HistoricalArms::release;
            else if (arms != "both") throw std::runtime_error("--historical-arms requires both, free or release");
        }
        else if (name == "--pose-ranker") {
            options.ranker = value();
            if (options.ranker.empty()) throw std::runtime_error("--pose-ranker requires a file");
        } else if (name == "--training") options.training = true;
        else if (name == "--worker") options.worker = true;
        else if (name == "--threads") {
            const std::string_view token(value());
            const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), options.threads);
            if (error != std::errc{} || end != token.data() + token.size()
                || options.threads == 0 || options.threads > 256)
                throw std::runtime_error("--threads requires an integer from 1 to 256");
        } else if (name == "--seed") {
            const std::string_view token(value());
            const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), options.seed);
            if (error != std::errc{} || end != token.data() + token.size())
                throw std::runtime_error("--seed requires an unsigned 64-bit integer");
        } else throw std::runtime_error("unknown option " + std::string(name));
    }
    if (options.receptor.empty() || (!options.worker && options.ligand.empty()) || !options.center || !options.size)
        throw std::runtime_error(std::string(usage));
    if (options.worker && (options.ranker.empty() || seen.contains("--ligand") || seen.contains("--seed") ||
                           options.training || seen.contains("--historical-guide") ||
                           seen.contains("--historical-output") || seen.contains("--historical-arms")))
        throw std::runtime_error("worker requires a ranker and accepts ligand and seed only through stdin");
    if (!options.site_field.empty() && (options.training || !options.historical_guide.empty() || options.ranker.empty()))
        throw std::runtime_error("site field requires a ranked archive request");
    if (options.site_field.empty() && (seen.contains("--site-strength") || options.site_extra))
        throw std::runtime_error("site search options require site field");
    if (!options.site_field.empty() && (!(options.site_strength > 0) || options.site_strength > 8))
        throw std::runtime_error("invalid site field strength");
    if (options.pair_field.empty() && seen.contains("--pair-strength"))
        throw std::runtime_error("--pair-strength requires --pair-field");
    if (!options.pair_field.empty() && (options.worker || !(options.pair_strength > 0)
                                       || options.pair_strength > dock::pair_field::strength_limit))
        throw std::runtime_error("pair field requires a single archive request and strength in (0, 8]");
    if (!options.proposals.empty() && (options.training || options.worker || !options.ranker.empty() ||
        !options.pair_field.empty() || options.pocket_triplets || options.fragment_beam ||
        !options.site_field.empty() || seen.contains("--search-budget") ||
        seen.contains("--historical-guide") || seen.contains("--historical-output") ||
        seen.contains("--historical-arms")))
        throw std::runtime_error("proposals require standalone refinement");
    if (options.training && !options.ranker.empty())
        throw std::runtime_error("--training and --pose-ranker are mutually exclusive");
    if ((seen.contains("--spacing") || options.undertow) && (options.training || options.worker || !options.ranker.empty()))
        throw std::runtime_error("custom spacing and Undertow require an unranked single archive");
    if (seen.contains("--historical-guide") || seen.contains("--historical-output") || seen.contains("--historical-arms")) {
        if (options.historical_guide.empty() || options.historical_output.empty() || options.ranker.empty())
            throw std::runtime_error("historical search requires --historical-guide, --historical-output and --pose-ranker");
        if (std::filesystem::exists(std::filesystem::symlink_status(options.historical_output)))
            throw std::runtime_error("historical output already exists");
    }
    const auto c = *options.center;
    const auto w = *options.size;
    for (const auto [center, width] : {std::pair{c.x, w.x}, std::pair{c.y, w.y}, std::pair{c.z, w.z}}) {
        if (width <= 0 || !std::isfinite(1.0f / width) || center - width * .5f >= center + width * .5f)
            throw std::runtime_error("each box width must be positive and representable at its center");
    }
    return options;
}

template<std::unsigned_integral Integer>
void append(std::string& bytes, Integer value) {
    for (unsigned shift = 0; shift < sizeof(value) * 8; shift += 8)
        bytes.push_back(static_cast<char>((value >> shift) & 0xff));
}

void append(std::string& bytes, float value) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite value in native pose archive");
    append(bytes, std::bit_cast<std::uint32_t>(value));
}

void append_point(std::string& bytes, dock::Vec point) {
    append(bytes, point.x);
    append(bytes, point.y);
    append(bytes, point.z);
}

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> values{};
    for (std::uint32_t value = 0; value < values.size(); ++value) {
        auto crc = value;
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
        values[value] = crc;
    }
    return values;
}();

std::uint32_t crc32(std::string_view bytes) {
    std::uint32_t crc = 0xffffffffu;
    for (const unsigned char byte : bytes) crc = crc_table[(crc ^ byte) & 0xff] ^ (crc >> 8);
    return crc ^ 0xffffffffu;
}

std::string heavy_key(const dock::Result& pose, const dock::Ligand& ligand) {
    std::string key;
    key.reserve(ligand.heavy_atoms.size() * 3 * sizeof(float));
    for (const auto atom : ligand.heavy_atoms) {
        const auto point = pose.coordinates.at(atom);
        for (float value : {point.x, point.y, point.z}) append(key, value == 0.0f ? 0.0f : value);
    }
    return key;
}

std::uint32_t count(std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) throw std::runtime_error("pose archive field too large");
    return static_cast<std::uint32_t>(value);
}

std::vector<dock::HistoricalMapping> read_historical_guide(const std::filesystem::path& path,
                                                          const dock::Ligand& ligand) {
    constexpr std::uintmax_t size_limit = 1024 * 1024;
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) > size_limit)
        throw std::runtime_error("historical guide must be a regular file no larger than 1 MiB");
    std::ifstream input(path);
    const auto token = [&]() {
        std::string value;
        if (!(input >> value)) throw std::runtime_error("truncated historical guide");
        return value;
    };
    const auto integer = [&]() {
        const auto text = token();
        unsigned value{};
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size())
            throw std::runtime_error("historical guide counts must be unsigned integers");
        return value;
    };
    const auto point_coordinate = [&]() {
        const auto text = token();
        char* end = nullptr;
        const auto value = std::strtof(text.c_str(), &end);
        if (end == text.c_str() || end != text.c_str() + text.size() || !std::isfinite(value) || std::abs(value) > 10000)
            throw std::runtime_error("historical coordinates must be finite and within 10000 angstroms");
        return value;
    };
    if (token() != "FDHMAP1") throw std::runtime_error("invalid historical guide version");
    std::unordered_map<std::string_view, unsigned> atoms;
    for (const auto atom : ligand.heavy_atoms) atoms.emplace(ligand.names.at(atom), atom);
    std::vector<dock::HistoricalMapping> mappings;
    std::string kind;
    while (input >> kind) {
        if (kind != "map" || mappings.size() == dock::historical_mapping_limit)
            throw std::runtime_error("invalid historical map header or mapping count");
        const unsigned starts = integer();
        const unsigned targets = integer();
        if (targets < dock::historical_min_mapped || targets > ligand.heavy_atoms.size())
            throw std::runtime_error("invalid number of mapped historical atoms");
        dock::HistoricalMapping mapping{{}, starts};
        mapping.targets.reserve(targets);
        std::unordered_set<unsigned> used;
        for (unsigned i = 0; i < targets; ++i) {
            const auto name = token();
            const auto atom = atoms.find(name);
            if (atom == atoms.end()) throw std::runtime_error("unknown query heavy atom in historical guide: " + name);
            if (!used.insert(atom->second).second) throw std::runtime_error("duplicate query atom in historical guide: " + name);
            mapping.targets.push_back({atom->second, {point_coordinate(), point_coordinate(), point_coordinate()}});
        }
        mappings.push_back(std::move(mapping));
    }
    if (!input.eof()) throw std::runtime_error("could not read historical guide");
    dock::validate_historical_mappings(ligand, mappings);
    return mappings;
}

void append_historical_arm(std::string& bytes, dock::HistoricalArms arm, std::span<const dock::Atom> receptor,
                           const dock::Ligand& ligand, const dock::PoseRanker& ranker,
                           std::span<const dock::Result> baseline,
                           std::span<const dock::HistoricalCandidate> candidates) {
    std::vector<dock::Result> pool(baseline.begin(), baseline.end());
    pool.reserve(pool.size() + candidates.size());
    std::unordered_set<std::string> seen;
    for (const auto& pose : baseline) seen.insert(heavy_key(pose, ligand));
    std::vector<unsigned> stages;
    for (const auto& candidate : candidates) {
        if (seen.insert(heavy_key(candidate.pose, ligand)).second) {
            stages.push_back(candidate.stage);
            pool.push_back(candidate.pose);
        }
    }
    const auto ranked = ranker.rank(receptor, ligand, pool, mode_limit);
    if (ranked.indices.size() != std::min<std::size_t>(mode_limit, pool.size()) ||
        ranked.evidence.size() != pool.size() || ranked.preference.size() != pool.size())
        throw std::runtime_error("ranker output counts do not match the historical pose pool");
    append(bytes, static_cast<std::uint32_t>(arm));
    append(bytes, count(stages.size()));
    append(bytes, count(ranked.indices.size()));
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto& pose = pool[baseline.size() + i];
        append(bytes, count(stages[i]));
        append(bytes, pose.score);
        for (const auto atom : ligand.heavy_atoms) append_point(bytes, pose.coordinates.at(atom));
    }
    for (const auto i : ranked.indices) append(bytes, count(i));
    for (const auto value : ranked.evidence) append(bytes, value);
    for (const auto value : ranked.preference) append(bytes, value);
}

void write_historical(const Options& options, const dock::Grid& grid, std::span<const dock::Atom> receptor,
                      const dock::Ligand& ligand, const dock::PoseRanker& ranker,
                      const dock::SearchOptions& search, std::span<const dock::HistoricalMapping> mappings,
                      std::span<const dock::Result> baseline, std::uint32_t base_checksum) {
    const auto arms = options.historical_arms;
    const auto extra = dock::search_historical(grid, ligand, search, mappings, arms);
    std::string bytes("FDHIST1\0", 8);
    append(bytes, base_checksum);
    append(bytes, count(baseline.size()));
    append(bytes, count(ligand.heavy_atoms.size()));
    append(bytes, count(extra.starts));
    append(bytes, arms == dock::HistoricalArms::both ? std::uint32_t{2} : std::uint32_t{1});
    if (arms != dock::HistoricalArms::release)
        append_historical_arm(bytes, dock::HistoricalArms::free, receptor, ligand, ranker, baseline, extra.free);
    if (arms != dock::HistoricalArms::free)
        append_historical_arm(bytes, dock::HistoricalArms::release, receptor, ligand, ranker, baseline, extra.release);
    append(bytes, crc32(bytes));

    if (std::filesystem::exists(std::filesystem::symlink_status(options.historical_output)))
        throw std::runtime_error("historical output already exists");
    std::ofstream output(options.historical_output, std::ios::binary);
    if (!output.write(bytes.data(), static_cast<std::streamsize>(bytes.size())) || !output.flush())
        throw std::runtime_error("could not write historical pose sidecar");
}

// Own at most one grid. The native grid enforces its 768 MiB map limit.
class PocketGrid {
    std::span<const dock::Atom> receptor_;
    dock::Box box_;
    unsigned threads_;
    float spacing_;
    std::unique_ptr<dock::Grid> grid_;
    std::unique_ptr<dock::Grid> guided_;
    std::vector<dock::SiteMarker> marker_;
    float strength_{};
    std::uint64_t resident_{};
    bool incremental_{};

    void reset() {
        guided_.reset();
        grid_.reset();
        resident_ = 0;
        incremental_ = false;
    }

public:
    PocketGrid(std::span<const dock::Atom> receptor, dock::Box box, unsigned threads, float spacing = 0.375f)
        : receptor_(receptor), box_(box), threads_(threads), spacing_(spacing) {}

    const dock::Grid& prepare(const dock::Ligand& ligand) {
        static_assert(dock::type_count <= 64);
        std::uint64_t needed{};
        for (const auto i : ligand.heavy_atoms)
            needed |= std::uint64_t{1} << dock::type_index(ligand.atoms.at(i).type);
        const bool share = grid_ && incremental_ &&
            grid_->permits_incremental_archive_maps(std::popcount(needed), threads_);
        if (grid_ && (share ? (needed & resident_) == needed : !incremental_ && needed == resident_))
            return *grid_;

        if (share) {
            // New atom types change the set of maps. A guided copy made
            // before this point cannot be reused for the enlarged grid.
            guided_.reset();
            try {
                grid_->prepare(std::span(&ligand, 1), threads_);
                resident_ |= needed;
                return *grid_;
            } catch (const std::exception&) {
                // A large union can exceed the native memory cap even when the
                // request fits alone. Discard any partially prepared state.
                reset();
            }
        }

        reset();
        auto grid = std::make_unique<dock::Grid>(receptor_, std::span(&ligand, 1), box_, spacing_, threads_);
        incremental_ = grid->permits_incremental_archive_maps(std::popcount(needed), threads_);
        resident_ = needed;
        grid_ = std::move(grid);
        return *grid_;
    }

    const dock::Grid& guided(std::span<const dock::SiteMarker> marker, float strength) {
        const auto matches = [](const auto& a, const auto& b) {
            return a.element == b.element && a.position.x == b.position.x &&
                   a.position.y == b.position.y && a.position.z == b.position.z;
        };
        if (guided_ && strength == strength_ &&
            std::equal(marker.begin(), marker.end(), marker_.begin(), marker_.end(), matches))
            return *guided_;
        guided_.reset();
        auto copy = std::make_unique<dock::Grid>(*grid_);
        copy->add_site_prior(marker, strength, threads_);
        marker_.assign(marker.begin(), marker.end());
        strength_ = strength;
        guided_ = std::move(copy);
        return *guided_;
    }
};

// Derive candidate contact triangles directly from chemically typed minima
// of the receptor's energy maps. No previous bound molecule is required.
std::vector<dock::ContactTriplet> pocket_triplets(const dock::Grid& grid,
        const dock::Ligand& ligand, std::span<const dock::Atom> receptor) {
    using dock::ContactKind;
    struct Anchor {
        dock::ContactPoint point;
        float score;
    };
    constexpr unsigned kinds = 5;
    if (ligand.heavy_atoms.size() < 6 || ligand.heavy_atoms.size() > 96) return {};
    std::array<std::vector<Anchor>, kinds> candidates;
    std::array<unsigned, kinds> counts{};
    std::array<bool, dock::type_count> visited{};
    for (const auto index : ligand.heavy_atoms) {
        const auto type = ligand.atoms[index].type;
        const auto chem = dock::chemistry(type);
        const std::array<bool, kinds> matches{chem.donor, chem.acceptor, chem.charge > 0,
                                               chem.charge < 0, chem.hydrophobic};
        for (unsigned kind = 0; kind < kinds; ++kind) counts[kind] += matches[kind];
        if (visited[dock::type_index(type)]) continue;
        visited[dock::type_index(type)] = true;
        const auto anchors = grid.anchors(type);
        for (unsigned k = 0; k < std::min<std::size_t>(8, anchors.size()); ++k) {
            const auto point = anchors[k];
            const auto energy = grid.sample(type, point).score;
            for (unsigned kind = 0; kind < kinds; ++kind) {
                if (!matches[kind]) continue;
                dock::Vec direction{};
                if (kind < 2) {
                    float nearest = 3.8f;
                    for (const auto& atom : receptor) {
                        const auto other = dock::chemistry(atom.type);
                        if (!(kind == 0 ? other.acceptor : other.donor)) continue;
                        const auto delta = atom.position - point;
                        const float distance = dock::length(delta);
                        if (distance > 2.1f && distance < nearest) {
                            nearest = distance;
                            direction = delta * (1.f / distance);
                        }
                    }
                }
                candidates[kind].push_back({{static_cast<ContactKind>(kind), point, direction}, energy});
            }
        }
    }
    std::vector<Anchor> kept;
    for (auto& group : candidates) {
        std::stable_sort(group.begin(), group.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
        std::vector<Anchor> different;
        for (const auto& anchor : group) {
            if (std::ranges::any_of(different, [&](const auto& previous) {
                    return dock::length(anchor.point.position - previous.point.position) < 1.4f;
                })) continue;
            different.push_back(anchor);
            if (different.size() == 5) break;
        }
        kept.insert(kept.end(), different.begin(), different.end());
    }
    float extent = 0.f;
    for (const auto i : ligand.heavy_atoms)
        for (const auto j : ligand.heavy_atoms)
            extent = std::max(extent, dock::length(ligand.atoms[i].position - ligand.atoms[j].position));
    const float maximum = std::min(14.f, extent * 1.4f + 1.f);
    struct Triangle { dock::ContactTriplet points; float score; };
    std::vector<Triangle> options;
    for (unsigned a = 0; a < kept.size(); ++a) for (unsigned b = a + 1; b < kept.size(); ++b)
        for (unsigned c = b + 1; c < kept.size(); ++c) {
            const dock::ContactTriplet points{kept[a].point, kept[b].point, kept[c].point};
            std::array<unsigned, kinds> needed{};
            for (const auto& p : points) ++needed[static_cast<unsigned>(p.kind)];
            bool compatible = true;
            for (unsigned k = 0; k < kinds; ++k) compatible &= needed[k] <= counts[k];
            if (!compatible || (needed[4] == 3 && counts[0] + counts[1] + counts[2] + counts[3] > 0)) continue;
            const auto ab = points[1].position - points[0].position;
            const auto ac = points[2].position - points[0].position;
            const auto bc = points[2].position - points[1].position;
            const float longest = std::max({dock::length(ab), dock::length(ac), dock::length(bc)});
            const float shortest = std::min({dock::length(ab), dock::length(ac), dock::length(bc)});
            if (shortest < 2.f || longest > maximum) continue;
            const float area = dock::length(dock::cross(ab, ac)) / (longest * longest);
            if (area < .16f) continue;
            const float score = kept[a].score + kept[b].score + kept[c].score - .6f * area;
            options.push_back({points, score});
        }
    std::stable_sort(options.begin(), options.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
    std::vector<dock::ContactTriplet> result;
    for (const auto& candidate : options) {
        if (std::ranges::any_of(result, [&](const auto& previous) {
                for (const auto& point : candidate.points) {
                    if (!std::ranges::any_of(previous, [&](const auto& p) {
                        return p.kind == point.kind && dock::length(p.position - point.position) < 1.6f;
                    })) return false;
                }
                return true;
            })) continue;
        result.push_back(candidate.points);
        if (result.size() == 24) break;
    }
    return result;
}

std::vector<std::vector<dock::Vec>> read_proposals(const std::filesystem::path& file,
                                                   const dock::Ligand& ligand) {
    std::ifstream input(file);
    std::string word;
    unsigned count{}, atoms{};
    if (!(input >> word >> count >> atoms) || word != "PROPOSALS1" || !count || count > 1152 ||
        atoms != ligand.heavy_atoms.size() || atoms < 3 || std::uint64_t{count} * atoms > 1000000)
        throw std::runtime_error("invalid proposal dimensions");
    for (const auto atom : ligand.heavy_atoms)
        if (!(input >> word) || word != ligand.names.at(atom))
            throw std::runtime_error("proposal atom names differ from the ligand");
    std::vector<std::vector<dock::Vec>> proposals(count, std::vector<dock::Vec>(atoms));
    for (auto& points : proposals) {
        for (auto& p : points) {
            if (!(input >> p.x >> p.y >> p.z) || !std::isfinite(p.x) || !std::isfinite(p.y) ||
                !std::isfinite(p.z) || std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) > 10000.f)
                throw std::runtime_error("invalid coordinates in proposal");
        }
    }
    if (input >> word || !input.eof()) throw std::runtime_error("trailing proposal data");
    return proposals;
}

std::string build_archive(const Options& options, std::span<const dock::Atom> receptor,
                          const dock::Ligand& ligand, const dock::PoseRanker* ranker,
                          PocketGrid& grids) {
    std::string names;
    std::unordered_set<std::string_view> seen_names;
    for (const auto atom : ligand.heavy_atoms) {
        const auto& name = ligand.names.at(atom);
        if (name.empty() || name.find('\0') != std::string::npos || !seen_names.insert(name).second)
            throw std::runtime_error("invalid or repeated ligand heavy-atom name");
        append(names, count(name.size()));
        names += name;
    }
    if (ligand.heavy_atoms.empty()) throw std::runtime_error("ligand has no heavy atoms");

    std::vector<dock::HistoricalMapping> mappings;
    if (!options.historical_guide.empty()) mappings = read_historical_guide(options.historical_guide, ligand);
    std::vector<float> coefficients;
    if (options.undertow) coefficients = dock::undertow::table(options.pair_field);
    else if (!options.pair_field.empty()) coefficients = dock::pair_field::read(options.pair_field);
    const dock::Box box{*options.center, *options.size};
    const auto& grid = grids.prepare(ligand);
    const bool guided = !options.site_field.empty();
    std::optional<dock::Grid> paired;
    if (!guided && !coefficients.empty()) {
        paired.emplace(grid);
        paired->add_pair_field(coefficients, options.pair_strength, options.threads);
    }
    dock::SearchOptions search;
    search.thorough();
    search.starts /= options.divisor;
    search.box_restart /= options.divisor;
    search.basin_restart /= options.divisor;
    search.conformers /= options.divisor;
    search.modes = mode_limit;
    search.seed = options.seed;
    search.threads = options.threads;
    auto triplets = options.pocket_triplets ? pocket_triplets(paired ? *paired : grid, ligand, receptor) : std::vector<dock::ContactTriplet>{};
    search.contact_triplets = triplets;
    std::vector<dock::Result> pool;
    search.fragment_beam = options.fragment_beam && !guided;
    std::vector<dock::SiteMarker> marker;
    if (guided) {
        std::ifstream input(options.site_field);
        dock::SiteMarker m;
        while (input >> m.position.x >> m.position.y >> m.position.z >> m.element)
            marker.push_back(m);
        if (!input.eof() || marker.empty()) throw std::runtime_error("invalid site field file");
        if (!options.site_extra) {
            search.starts /= 2;
            search.box_restart /= 2;
            search.basin_restart /= 2;
            search.conformers /= 2;
        }
    }
    std::vector<dock::Result> baseline;
    if (options.proposals.empty()) {
        baseline = dock::search(paired ? *paired : grid, box, ligand, search, &pool);
    } else {
        const auto points = read_proposals(options.proposals, ligand);
        pool = dock::refine_proposals(grid, ligand, search, points);
        if (!pool.empty()) {
            baseline.push_back(*std::min_element(pool.begin(), pool.end(), [](const auto& a, const auto& b) {
                return a.score < b.score;
            }));
        }
    }
    // Both fields change sampling only. Restore native energies for every
    // archived pose and selected baseline mode, including the internal strain.
    const auto restore = [&](dock::Result& pose, const dock::Grid& biased) {
        for (const auto atom : ligand.heavy_atoms) {
            const auto type = ligand.atoms[atom].type;
            const auto p = pose.coordinates[atom];
            pose.score += grid.sample(type, p).score - biased.sample(type, p).score;
        }
    };
    if (paired) {
        for (auto& pose : pool) restore(pose, *paired);
        for (auto& mode : baseline) restore(mode, *paired);
        std::stable_sort(baseline.begin(), baseline.end(), [](const auto& a, const auto& b) {
            return a.score < b.score;
        });
        paired.reset();
    }
    if (guided) {
        // Custom pair fields are per request. The ordinary site grid can
        // be shared by every compatible query in a library.
        if (!coefficients.empty()) {
            paired.emplace(grid);
            paired->add_pair_field(coefficients, options.pair_strength, options.threads);
            paired->add_site_prior(marker, options.site_strength, options.threads);
        }
        const auto& biased = paired ? *paired : grids.guided(marker, options.site_strength);
        std::vector<dock::Result> extra;
        auto guided_search = search;
        std::vector<dock::ContactTriplet> guided_triplets;
        if (!coefficients.empty() && options.pocket_triplets) {
            guided_triplets = pocket_triplets(biased, ligand, receptor);
            guided_search.contact_triplets = guided_triplets;
        }
        guided_search.fragment_beam = options.fragment_beam;
        if (options.site_extra) {
            guided_search.starts /= 2;
            guided_search.box_restart /= 2;
            guided_search.basin_restart /= 2;
            guided_search.conformers /= 2;
        }
        guided_search.seed += 1;
        dock::search(biased, box, ligand, guided_search, &extra);
        for (auto& pose : extra) {
            restore(pose, biased);
            pool.push_back(std::move(pose));
        }
    }
    const auto starts = search.starts + search.box_restart + search.basin_restart;
    const auto cap = starts + (guided ? (options.site_extra ? starts / 2u : starts) : 0u);
    if (pool.size() > cap || baseline.size() > mode_limit)
        throw std::runtime_error("native search exceeded its pose archive budget");

    std::unordered_map<std::string, std::uint32_t> unique;
    std::vector<std::uint32_t> first, lookup;
    unique.reserve(pool.size());
    for (std::uint32_t i = 0; i < pool.size(); ++i) {
        if (!std::isfinite(pool[i].score)) throw std::runtime_error("nonfinite native energy");
        const auto [entry, inserted] = unique.emplace(heavy_key(pool[i], ligand), count(first.size()));
        lookup.push_back(entry->second);
        if (inserted) first.push_back(i);
    }

    dock::PoseRanking ranked;
    std::vector<dock::PoseFeatures> features;
    if (ranker) {
        ranked = ranker->rank(receptor, ligand, pool, mode_limit);
        if (ranked.indices.size() != std::min<std::size_t>(mode_limit, first.size()) ||
            ranked.evidence.size() != pool.size() || ranked.preference.size() != pool.size())
            throw std::runtime_error("ranker output counts do not match the native pool");
    }
    if (options.training) {
        features = dock::pose_features(receptor, ligand, pool);
        if (features.size() != pool.size()) throw std::runtime_error("feature count does not match the native pool");
    }

    // Little-endian header, length-prefixed names, pose records, and a trailing CRC-32.
    std::string bytes("FDARCH1\0", 8);
    append(bytes, ranker ? ranked_flag : options.training ? training_flag : std::uint32_t{});
    append(bytes, count(pool.size()));
    append(bytes, count(first.size()));
    append(bytes, count(ligand.heavy_atoms.size()));
    append(bytes, count(baseline.size()));
    append(bytes, count(ranked.indices.size()));
    append(bytes, options.training ? count(dock::PoseFeatures{}.size()) : std::uint32_t{});
    append(bytes, options.seed);
    append_point(bytes, box.center);
    append_point(bytes, box.size);
    bytes += names;
    for (const auto i : first) {
        append(bytes, i);
        append(bytes, pool[i].score);
        for (const auto atom : ligand.heavy_atoms) append_point(bytes, pool[i].coordinates.at(atom));
    }
    for (const auto& mode : baseline) {
        append(bytes, unique.at(heavy_key(mode, ligand)));
        append(bytes, mode.score);
    }
    for (const auto i : ranked.indices) append(bytes, lookup.at(i));
    if (ranker) {
        for (const auto i : first) {
            append(bytes, ranked.evidence[i]);
            append(bytes, ranked.preference[i]);
        }
    }
    if (options.training) {
        for (const auto i : first)
            for (const auto value : features[i]) append(bytes, value);
    }
    const auto checksum = crc32(bytes);
    append(bytes, checksum);
    if (!mappings.empty()) {
        std::vector<dock::Result> persisted;
        persisted.reserve(first.size());
        for (const auto i : first) persisted.push_back(pool[i]);
        write_historical(options, grid, receptor, ligand, *ranker, search, mappings, persisted, checksum);
    }
    return bytes;
}

std::string build_once(const Options& options) {
    const auto receptor = dock::read_receptor(options.receptor, options.chain);
    const auto ligand = dock::read_ligand(options.ligand);
    std::optional<dock::PoseRanker> ranker;
    if (!options.ranker.empty()) ranker.emplace(options.ranker);
    PocketGrid grids(receptor, {*options.center, *options.size}, options.threads, options.spacing);
    return build_archive(options, receptor, ligand, ranker ? &*ranker : nullptr, grids);
}

template<std::unsigned_integral Integer>
Integer decode(const char* bytes) {
    Integer result{};
    for (std::size_t i = 0; i < sizeof(Integer); ++i)
        result |= static_cast<Integer>(static_cast<unsigned char>(bytes[i])) << (8 * i);
    return result;
}

void respond(std::ostream& output, std::uint32_t status, std::string_view bytes) {
    std::string header;
    append(header, status);
    append(header, count(bytes.size()));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!output.flush()) throw std::runtime_error("could not write worker response");
}

int worker(Options options, std::istream& input, std::ostream& output) {
    constexpr std::size_t maximum_path = 4096;
    constexpr std::uint32_t maximum_frame = 1024 * 1024;
    constexpr std::uintmax_t maximum_ligand = 16 * 1024 * 1024;
    const auto receptor = dock::read_receptor(options.receptor, options.chain);
    const dock::PoseRanker ranker(options.ranker);
    PocketGrid grids(receptor, {*options.center, *options.size}, options.threads);
    std::array<char, sizeof(std::uint32_t)> header{};
    for (;;) {
        input.read(header.data(), header.size());
        if (input.eof() && input.gcount() == 0) return 0;
        if (!input || decode<std::uint32_t>(header.data()) > maximum_frame) {
            respond(output, 1, "invalid worker frame length");
            return 1;
        }
        std::string payload(decode<std::uint32_t>(header.data()), '\0');
        if (!input.read(payload.data(), static_cast<std::streamsize>(payload.size()))) {
            respond(output, 1, "truncated worker frame");
            return 1;
        }
        std::string bytes;
        try {
            constexpr auto seed_size = sizeof(options.seed);
            if (payload.size() <= seed_size || payload.size() > seed_size + maximum_path ||
                payload.find('\0', seed_size) != std::string::npos)
                throw std::runtime_error("invalid worker ligand path");
            options.seed = decode<std::uint64_t>(payload.data());
            options.ligand = payload.substr(seed_size);
            if (!std::filesystem::is_regular_file(options.ligand) ||
                std::filesystem::file_size(options.ligand) > maximum_ligand)
                throw std::runtime_error("worker ligand must be a regular file no larger than 16 MiB");
            const auto ligand = dock::read_archive_worker_ligand(options.ligand);
            bytes = build_archive(options, receptor, ligand, &ranker, grids);
        } catch (const std::exception& error) {
            respond(output, 1, std::string_view(error.what()).substr(0, 4096));
            continue;
        }
        respond(output, 0, bytes);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        const auto options = parse(argc, argv);
        if (options.worker) {
            std::ios::sync_with_stdio(false);
            std::cin.tie(nullptr);
            return worker(options, std::cin, std::cout);
        }
        const auto bytes = build_once(options);
        std::cout.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!std::cout.flush()) throw std::runtime_error("could not write native pose archive");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
