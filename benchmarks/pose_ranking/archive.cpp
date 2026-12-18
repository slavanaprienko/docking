// Write native candidate poses and optional ranking data without reference inputs.
#include "historical_search.hpp"
#include "pose_ranker.hpp"

#include <bit>
#include <charconv>
#include <concepts>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace {

constexpr std::string_view usage =
    "usage: fixed-dock-pose-archive --receptor FILE --ligand FILE --center X Y Z --size X Y Z "
    "[--chain ID] [--seed N] [--threads N] [--pose-ranker FDPOSE1 | --training] "
    "[--historical-guide FDHMAP1 --historical-output FDHIST1 [--historical-arms both|free|release]]";
constexpr unsigned mode_limit = 24;
constexpr std::uint32_t ranked_flag = 1, training_flag = 2;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Options {
    std::filesystem::path receptor, ligand, ranker;
    std::filesystem::path historical_guide, historical_output;
    std::string chain;
    std::optional<dock::Vec> center, size;
    std::uint64_t seed = 1;
    unsigned threads = 1;
    bool training = false;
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
        else if (name == "--chain") options.chain = value();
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
    if (options.receptor.empty() || options.ligand.empty() || !options.center || !options.size)
        throw std::runtime_error(std::string(usage));
    if (options.training && !options.ranker.empty())
        throw std::runtime_error("--training and --pose-ranker are mutually exclusive");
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

std::string build_archive(const Options& options) {
    const auto receptor = dock::read_receptor(options.receptor, options.chain);
    const auto ligand = dock::read_ligand(options.ligand);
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

    std::optional<dock::PoseRanker> ranker;
    if (!options.ranker.empty()) ranker.emplace(options.ranker);
    std::vector<dock::HistoricalMapping> mappings;
    if (!options.historical_guide.empty()) mappings = read_historical_guide(options.historical_guide, ligand);
    const dock::Box box{*options.center, *options.size};
    const dock::Grid grid(receptor, std::span(&ligand, 1), box, 0.375f, options.threads);
    dock::SearchOptions search;
    search.thorough();
    search.modes = mode_limit;
    search.seed = options.seed;
    search.threads = options.threads;
    std::vector<dock::Result> pool;
    const auto baseline = dock::search(grid, box, ligand, search, &pool);
    if (pool.size() > search.starts + search.box_restart + search.basin_restart || baseline.size() > mode_limit)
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

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        const auto bytes = build_archive(parse(argc, argv));
        std::cout.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!std::cout.flush()) throw std::runtime_error("could not write native pose archive");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
