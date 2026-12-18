#include "dock.hpp"
#include "placement_guide.hpp"
#include "pose_ranker.hpp"
#include "template_packing.hpp"

#include <cerrno>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace {

namespace fs = std::filesystem;
using dock::Vec;

constexpr std::string_view help = "fixed-dock " FIXED_DOCK_VERSION R"(
Dock small molecules into a rigid protein using PDB mmCIF and CCD CIF.

Usage:
  fixed-dock --receptor protein.cif --ligand component.cif \
      --center X Y Z --size X Y Z --out poses.cif
  fixed-dock --receptor protein.cif --ligand-batch library.cif \
      --center X Y Z --size X Y Z --scores-out scores.tsv
  fixed-dock --receptor protein.cif --ligand-list - \
      --center X Y Z --size X Y Z --scores-out -

Batch inputs repeat --ligand or stream CCD data blocks with --ligand-batch.
Use --out-dir for pose files or --scores-out for the first pose's score per ligand.
Use - for standard input with --ligand-batch or standard output with --scores-out.
With --ligand-list, read one CCD file path per line from a file or standard input.
An empty line flushes pending scores. Use --scores-out - to receive the scores.
Stream poses and counts with --ligand-list, --scores-out - and --out-dir.
Use a new or empty output directory for indexed pose files in this mode.
The entire batch shares one set of receptor interaction maps.

  --ligand-protonation MODE
                       auto (default) follows prepared CCD tags, otherwise uses infer.
                       supplied uses explicit H atoms and formal charges. infer applies
                       the original amine and amidine rules to every record.
  --chain ID           Restrict the receptor to a label_asym_id.
  --spacing A          Maximum grid cell width in angstroms (default 0.375).
  --grid-cache DIR     Reuse prepared receptor interaction maps across runs.
  --prepare-maps       Populate all heavy-atom maps in --grid-cache and exit.
  --score-weights FILE  Use calibrated interaction coefficients from an FDWEIGHTS file.
  --pose-ranker FILE   Select poses from the entire refinement pool with an FDPOSE1 model.
                       Implies --thorough unless --iterative is set. Scores stay native
                       energies. The first pose may have a higher energy than later poses.
  --hotspots FILE      Add experimentally anchored contact fields to a weighted score.
  --water-sites FILE   Use FDWATER1 crystallographic water sites during refinement.
  --water-weight W     Scale the occupancy term (default 1, range 0–4).
  --water-bridge W     Add water-mediated polar attraction (default 0, range 0–1).
  --guide FILE         Seed a single CCD search from a prepared ligand crystal guide.
  --contact-triplets FILE  Seed from typed contacts in an FDTRIPLET1 file.
  --guide-score W      Rank poses with a shared-core score using the related-ligand guide.
  --guide-tail         Keep the first three native modes and favor guide fit in the remaining slots.
  --candidates-out FILE  With --out, save all valid refinements before diversity filtering.
  --candidates-dir DIR   With --out-dir, save matching files in a separate new or empty directory.
                       Candidate files contain native and signed packing scores in start order.
  --thorough           Use 120 diverse conformers, 128 orientations, 64 steps, 768 starts,
                       256 relaxed box restarts and 128 basin restarts. Keeps scoring unchanged.
  --iterative          As --thorough, with 1,536 basin trials in up to 24 independent walks.
  --conformers N       Conformer budget (default 24).
  --diverse-conformers Keep low-strain conformers and widen ligand shape coverage.
  --orientations N     Orientation budget per conformer (default 64).
  --starts N           Pose refinement budget (default 96).
  --box-restart N      Up to N additional refinements from rotations at the supplied box center.
                       Uses seed + 102 with 64-bit wraparound (default 0).
                       --guide and --staged apply to the primary search.
  --relax-box          Allow box restart placements to translate up to 3 Å before selection.
  --basin-restart N    Use up to N additional refinements around distinct primary poses (default 0).
  --steps N            Refinement iteration budget (default 36).
  --staged             Probe more starts briefly, then refine distinct low-score poses.
  --modes N            Maximum number of output poses (default 9).
  --threads N          Worker count (default logical CPU count).
  --seed N             Deterministic sampling seed (default 1).
  --help               Show this help.
  --version            Show the version.
)";

struct Options {
    fs::path receptor, ligand_batch, ligand_list, output, output_directory, scores_output, grid_cache;
    fs::path score_weights, pose_ranker, hotspots, hydration_sites, contact_triplets;
    fs::path guide, candidates_output, candidates_directory;
    std::vector<fs::path> ligands;
    std::string chain;
    dock::LigandProtonation protonation = dock::LigandProtonation::from_file;
    std::optional<Vec> center, size;
    float spacing = 0.375f;
    dock::SearchOptions search;
    bool prepare_maps = false;
};

template<class T>
T integer(const char* argument, std::string_view option) {
    const std::string_view token(argument);
    T value;
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size()
        || (value == 0 && option != "--seed" && option != "--box-restart" && option != "--basin-restart")) {
        throw std::runtime_error(std::string(option) + " requires a valid integer");
    }
    return value;
}

float number(const char* argument, std::string_view option) {
    char* end;
    const float value = std::strtof(argument, &end);
    if (end == argument || *end != '\0' || !std::isfinite(value) || std::abs(value) > 10000) {
        throw std::runtime_error(std::string(option) + " requires a finite coordinate in angstroms");
    }
    return value;
}

Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string_view> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option != "--ligand" && !seen.insert(option).second) {
            throw std::runtime_error("repeated option " + std::string(option));
        }
        const auto value = [&] {
            if (++i >= argc) throw std::runtime_error("missing argument for " + std::string(option));
            return argv[i];
        };
        const auto vector = [&] {
            return Vec{number(value(), option), number(value(), option), number(value(), option)};
        };
        if (option == "--receptor") options.receptor = value();
        else if (option == "--ligand") options.ligands.emplace_back(value());
        else if (option == "--ligand-protonation") {
            const std::string_view mode(value());
            if (mode == "supplied") options.protonation = dock::LigandProtonation::supplied;
            else if (mode == "infer") options.protonation = dock::LigandProtonation::infer;
            else if (mode != "auto") throw std::runtime_error("--ligand-protonation expects auto, infer or supplied");
        }
        else if (option == "--ligand-batch") options.ligand_batch = value();
        else if (option == "--ligand-list") options.ligand_list = value();
        else if (option == "--out") options.output = value();
        else if (option == "--out-dir") options.output_directory = value();
        else if (option == "--candidates-out" || option == "--candidates-dir") {
            auto& path = option == "--candidates-out" ? options.candidates_output : options.candidates_directory;
            path = value();
            if (path.empty() || path == "-") throw std::runtime_error(std::string(option) + " requires a path");
        }
        else if (option == "--scores-out") options.scores_output = value();
        else if (option == "--chain") options.chain = value();
        else if (option == "--center") options.center = vector();
        else if (option == "--size") options.size = vector();
        else if (option == "--spacing") options.spacing = number(value(), option);
        else if (option == "--grid-cache") options.grid_cache = value();
        else if (option == "--prepare-maps") options.prepare_maps = true;
        else if (option == "--score-weights") {
            options.score_weights = value();
            if (options.score_weights.empty()) throw std::runtime_error("--score-weights requires a file path");
        }
        else if (option == "--pose-ranker") {
            options.pose_ranker = value();
            if (options.pose_ranker.empty()) throw std::runtime_error("--pose-ranker requires a file path");
        }
        else if (option == "--hotspots") {
            options.hotspots = value();
            if (options.hotspots.empty()) throw std::runtime_error("--hotspots requires a file path");
        }
        else if (option == "--water-sites") {
            options.hydration_sites = value();
            if (options.hydration_sites.empty()) throw std::runtime_error("--water-sites requires a file path");
        }
        else if (option == "--water-weight") options.search.hydration_weight = number(value(), option);
        else if (option == "--water-bridge") options.search.water_bridge = number(value(), option);
        else if (option == "--contact-triplets") {
            options.contact_triplets = value();
            if (options.contact_triplets.empty()) throw std::runtime_error("--contact-triplets requires a file path");
        }
        else if (option == "--guide") {
            options.guide = value();
            if (options.guide.empty()) throw std::runtime_error("--guide requires a file path");
        }
        else if (option == "--guide-score") options.search.guide_score = number(value(), option);
        else if (option == "--guide-tail") options.search.guide_tail = true;
        else if (option == "--thorough" || option == "--iterative") continue; // Apply the preset after parsing.
        else if (option == "--conformers") options.search.conformers = integer<unsigned>(value(), option);
        else if (option == "--diverse-conformers") options.search.diverse_conformers = true;
        else if (option == "--orientations") options.search.orientations = integer<unsigned>(value(), option);
        else if (option == "--starts") options.search.starts = integer<unsigned>(value(), option);
        else if (option == "--box-restart") options.search.box_restart = integer<unsigned>(value(), option);
        else if (option == "--relax-box") options.search.relax_box = true;
        else if (option == "--basin-restart") options.search.basin_restart = integer<unsigned>(value(), option);
        else if (option == "--steps") options.search.steps = integer<unsigned>(value(), option);
        else if (option == "--staged") options.search.staged = true;
        else if (option == "--modes") options.search.modes = integer<unsigned>(value(), option);
        else if (option == "--threads") options.search.threads = integer<unsigned>(value(), option);
        else if (option == "--seed") options.search.seed = integer<std::uint64_t>(value(), option);
        else throw std::runtime_error("unknown option " + std::string(option));
    }
    if (options.receptor.empty() || !options.center || !options.size) {
        throw std::runtime_error("--receptor, --center and --size are required");
    }
    if (seen.contains("--thorough") && seen.contains("--iterative"))
        throw std::runtime_error("select only one search preset");
    if (!options.pose_ranker.empty() && (options.prepare_maps || options.search.guide_tail ||
                                        options.search.guide_score > 0)) {
        throw std::runtime_error("--pose-ranker conflicts with --prepare-maps, --guide-score and --guide-tail");
    }
    if (seen.contains("--thorough") || seen.contains("--iterative") || !options.pose_ranker.empty()) {
        for (auto flag : {"--starts", "--box-restart", "--basin-restart", "--conformers",
                          "--orientations", "--steps", "--staged"}) {
            if (seen.contains(flag))
                throw std::runtime_error(std::string("search preset conflicts with ") + flag);
        }
        options.search.thorough(seen.contains("--iterative"));
    }
    if (options.search.relax_box && !options.search.box_restart) {
        throw std::runtime_error("--relax-box requires a positive --box-restart");
    }
    if (!options.hotspots.empty() && options.score_weights.empty()) {
        throw std::runtime_error("--hotspots requires --score-weights");
    }
    const int sources = static_cast<int>(!options.ligands.empty())
                      + static_cast<int>(!options.ligand_batch.empty())
                      + static_cast<int>(!options.ligand_list.empty());
    if (!options.prepare_maps && sources != 1) {
        throw std::runtime_error("specify --ligand, --ligand-batch or --ligand-list");
    }
    if (!options.guide.empty() && (options.ligands.size() != 1 || options.search.staged)) {
        throw std::runtime_error("--guide requires a single --ligand and conventional search");
    }
    if (options.search.guide_tail && options.guide.empty()) {
        throw std::runtime_error("--guide-tail requires --guide");
    }
    if (options.search.guide_score < 0 || options.search.guide_score > 3
        || (options.search.guide_score > 0 && options.guide.empty())) {
        throw std::runtime_error("--guide-score requires --guide and a weight in [0, 3]");
    }
    if (options.search.hydration_weight < 0 || options.search.hydration_weight > 4
        || options.search.water_bridge < 0 || options.search.water_bridge > 1
        || (options.hydration_sites.empty() && (seen.contains("--water-weight") || seen.contains("--water-bridge")))) {
        throw std::runtime_error("water scoring requires --water-sites, weight in [0, 4] and bridge strength in [0, 1]");
    }
    if (options.spacing < 0.01f || options.size->x <= 0 || options.size->y <= 0 || options.size->z <= 0) {
        throw std::runtime_error("--size values must be positive and --spacing must be at least 0.01 Å");
    }
    const int destinations = static_cast<int>(!options.output.empty())
                           + static_cast<int>(!options.output_directory.empty())
                           + static_cast<int>(!options.scores_output.empty());
    const bool combined_list = !options.ligand_list.empty() && options.output.empty()
                            && !options.output_directory.empty() && options.scores_output == "-";
    if (options.prepare_maps && (options.grid_cache.empty() || sources || destinations)) {
        throw std::runtime_error("--prepare-maps requires --grid-cache and a receptor box");
    }
    if (!options.prepare_maps && destinations != 1 && !combined_list) {
        throw std::runtime_error("specify one of --out, --out-dir or --scores-out");
    }
    if (!options.output.empty() && options.ligands.size() != 1) {
        throw std::runtime_error("--out requires a single --ligand");
    }
    if (!options.candidates_output.empty() && options.output.empty()) {
        throw std::runtime_error("--candidates-out requires --out");
    }
    if (!options.candidates_directory.empty() && options.output_directory.empty()) {
        throw std::runtime_error("--candidates-dir requires --out-dir");
    }
    if (!options.ligand_list.empty() && options.scores_output != "-") {
        throw std::runtime_error("--ligand-list requires --scores-out -");
    }
    if (static_cast<std::uint64_t>(options.search.conformers) * options.search.orientations > 500000
        || std::uint64_t{options.search.starts} + options.search.box_restart > 100000
        || options.search.threads > 256) {
        throw std::runtime_error("search budget exceeds 500,000 conformer orientations, "
                                 "100,000 refinements, or 256 workers");
    }
    return options;
}

fs::path indexed_pose(const fs::path& directory, std::size_t index) {
    return directory / ("ligand-" + std::to_string(index) + "-poses.cif");
}

bool contains(const fs::path& directory, const fs::path& file) {
    return std::mismatch(directory.begin(), directory.end(), file.begin(), file.end()).first == directory.end();
}

void check_separate(const fs::path& poses, const fs::path& candidates) {
    const auto normalized = [](const fs::path& path) {
        auto result = fs::weakly_canonical(fs::absolute(path));
        if (!result.has_filename() && result != result.root_path()) result = result.parent_path();
#if defined(__APPLE__) || defined(_WIN32)
        // Two new paths cannot be compared by file identity yet.
        auto name = result.string();
        for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        result = name;
#endif
        return result;
    };
    const auto first = normalized(poses);
    const auto second = normalized(candidates);
    if (contains(first, second) || contains(second, first) ||
        (fs::exists(poses) && fs::exists(candidates) && fs::equivalent(poses, candidates))) {
        throw std::runtime_error("candidate output overlaps pose output " + poses.string());
    }
}

class OutputPaths {
public:
    explicit OutputPaths(const Options& options) {
        add_input(options.receptor);
        if (!options.guide.empty()) add_input(options.guide);
        if (!options.score_weights.empty()) add_input(options.score_weights);
        if (!options.pose_ranker.empty()) add_input(options.pose_ranker);
        for (const auto& ligand : options.ligands) add_input(ligand);
        if (!options.ligand_batch.empty() && options.ligand_batch != "-") add_input(options.ligand_batch);
    }

    void check(const fs::path& output, bool track_duplicate = true) {
        const auto canonical = fs::weakly_canonical(output);
        if (inputs_.contains(canonical)) {
            throw std::runtime_error("output would overwrite input " + canonical.string());
        }
        if (track_duplicate && !outputs_.insert(canonical).second) {
            throw std::runtime_error("duplicate output path " + output.string());
        }
        if (fs::is_regular_file(canonical) && fs::hard_link_count(canonical) > 1) {
            for (const auto& linked : links_) {
                if (fs::equivalent(canonical, linked)) {
                    throw std::runtime_error("output aliases an input or another output " + linked.string());
                }
            }
            links_.push_back(canonical);
        }
    }

    fs::path streamed_pose(const fs::path& directory, std::size_t index) {
        auto output = indexed_pose(directory, index);
        // Indexed filenames are unique unless the destination is an alias.
        if (fs::is_symlink(output)) throw std::runtime_error("pose output is a symlink " + output.string());
        check(output, false);
        return output;
    }

private:
    void add_input(const fs::path& input) {
        const auto canonical = fs::weakly_canonical(input);
        if (inputs_.insert(canonical).second && fs::is_regular_file(canonical)
            && fs::hard_link_count(canonical) > 1) links_.push_back(canonical);
    }

    std::set<fs::path> inputs_, outputs_;
    std::vector<fs::path> links_;
};

class PoseStreamOutputs {
public:
    PoseStreamOutputs(fs::path directory, const fs::path& grid_cache) {
        while (directory != directory.root_path() &&
               (!directory.has_filename() || directory.filename() == ".")) {
            directory = directory.parent_path();
        }
        if (directory.empty()) directory = ".";
        const auto status = fs::symlink_status(directory);
        if (directory == "-" || (fs::exists(status) &&
            (!fs::is_directory(status) || !fs::is_empty(directory)))) {
            throw std::runtime_error("pose stream requires a new or empty output directory " + directory.string());
        }
        directory_ = fs::weakly_canonical(fs::absolute(directory));
        if (!grid_cache.empty() && contains(directory_, fs::weakly_canonical(fs::absolute(grid_cache)))) {
            throw std::runtime_error("pose stream output directory contains the grid cache");
        }
        fs::create_directories(directory_);

        // Reserve the destination so two streams cannot claim it simultaneously.
        work_ = directory_ / ".fixed-dock";
#ifdef _WIN32
        if (!fs::create_directory(work_)) {
            throw std::runtime_error("cannot reserve pose output directory " + directory_.string());
        }
#else
        if (::mkdir(work_.c_str(), S_IRWXU) != 0) {
            throw std::system_error(errno, std::generic_category(), "cannot reserve pose output directory "
                                    + directory_.string());
        }
#endif
    }

    PoseStreamOutputs(const PoseStreamOutputs&) = delete;
    PoseStreamOutputs& operator=(const PoseStreamOutputs&) = delete;

    ~PoseStreamOutputs() {
        std::error_code error;
        fs::remove_all(work_, error);
    }

    void check_input(const std::string& line) const {
        if (line.find('\0') != std::string::npos) throw std::runtime_error("NUL in CCD file path");
        const auto input = fs::weakly_canonical(fs::absolute(line));
        if (contains(directory_, input)) {
            throw std::runtime_error("CCD input is inside the pose output directory " + line);
        }
        if (!fs::is_regular_file(input)) throw std::runtime_error("expected a regular CCD file " + line);
        if (fs::hard_link_count(input) > 1) {
            for (const auto& entry : fs::directory_iterator(directory_)) {
                if (entry.is_regular_file() && fs::equivalent(input, entry)) {
                    throw std::runtime_error("CCD input aliases a pose output " + line);
                }
            }
        }
    }

    fs::path path_for(std::size_t index) const {
        auto output = indexed_pose(directory_, index);
        if (fs::symlink_status(output).type() != fs::file_type::not_found) {
            throw std::runtime_error("pose output already exists " + output.string());
        }
        return output;
    }

    void write(const fs::path& output, const dock::Ligand& ligand, std::span<const dock::Result> results,
               std::span<const float> packing_scores = {}) const {
        const auto temporary = work_ / output.filename();
        dock::write_poses(temporary, ligand, results, packing_scores);
        // Publish the complete file and fail if a destination appeared during the search.
        fs::create_hard_link(temporary, directory_ / output.filename());
        fs::remove(temporary);
    }

private:
    fs::path directory_, work_;
};

std::vector<fs::path> outputs_for(const Options& options, OutputPaths& paths) {
    std::vector<fs::path> outputs;
    if (!options.scores_output.empty()) return outputs;
    for (const auto& ligand : options.ligands) {
        const auto output = options.output.empty()
            ? options.output_directory / (ligand.stem().string() + "-poses.cif")
            : options.output;
        if (!options.candidates_directory.empty() && fs::is_symlink(output)) {
            throw std::runtime_error("pose output is a symlink " + output.string());
        }
        paths.check(output);
        outputs.push_back(output);
    }
    return outputs;
}

bool regular_file(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

dock::PlacementGuide read_guide(const fs::path& path, const dock::Ligand& ligand) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read guide " + path.string());
    std::string version;
    std::size_t width{}, count{};
    if (!(input >> version >> width >> count)) {
        throw std::runtime_error("incomplete placement guide header in " + path.string());
    }
    const bool reference = version == "FDGUIDE2";
    if (reference ? (width < 3 || width != ligand.heavy_atoms.size() || count != 1)
                  : (version != "FDGUIDE1" || width < 8 || width > ligand.heavy_atoms.size()
                     || count < 1 || count > 16)) {
        throw std::runtime_error("invalid placement guide header in " + path.string());
    }

    dock::PlacementGuide guide;
    guide.use_reference_torsions = reference;
    guide.points.resize(width);
    for (auto& point : guide.points) {
        for (auto& coordinate : point) {
            if (!(input >> coordinate) || !std::isfinite(coordinate) || std::abs(coordinate) > 10000) {
                throw std::runtime_error("invalid template coordinate in " + path.string());
            }
        }
    }
    guide.correspondences.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::vector<unsigned> indices;
        indices.reserve(width);
        std::vector<bool> used(ligand.names.size());
        for (std::size_t j = 0; j < width; ++j) {
            std::string name;
            if (!(input >> name)) throw std::runtime_error("incomplete atom mapping in " + path.string());
            const auto atom = std::ranges::find_if(ligand.heavy_atoms, [&](unsigned index) {
                return ligand.names[index] == name;
            });
            if (atom == ligand.heavy_atoms.end() || used[*atom]) {
                throw std::runtime_error("unknown or repeated heavy atom in guide mapping " + name);
            }
            used[*atom] = true;
            indices.push_back(*atom);
        }
        guide.correspondences.push_back(std::move(indices));
    }
    std::string extra;
    if (input >> extra || input.bad()) throw std::runtime_error("unexpected guide data in " + path.string());
    return guide;
}

void read_ligand_list(std::istream& input, const std::string& source, std::size_t batch_size,
                      unsigned readers, dock::LigandProtonation protonation, const PoseStreamOutputs* pose_stream,
                      const PoseStreamOutputs* candidate_stream, const auto& consume) {
    std::vector<dock::Ligand> batch;
    batch.reserve(batch_size);
    std::vector<std::string> paths;
    if (readers > 1) paths.reserve(batch_size);
    bool ordered = readers == 1;
    const auto read_paths = [&] {
        if (paths.empty()) return;
        const auto start = batch.size();
        batch.resize(start + paths.size());
        std::vector<std::exception_ptr> errors(paths.size());
        // Store each result separately and report the first error in file order.
        dock::parallel_for(static_cast<unsigned>(paths.size()), readers, [&](unsigned i) {
            try {
                batch[start + i] = dock::read_ligand(paths[i], protonation);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        });
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        paths.clear();
    };
    std::size_t count = 0;
    const auto flush = [&] {
        read_paths();
        if (!batch.empty()) consume(batch, !ordered);
        batch.clear();
        ordered = readers == 1;
    };
    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            flush();
            continue;
        }
        if (pose_stream) pose_stream->check_input(line);
        if (candidate_stream) candidate_stream->check_input(line);
        if (!ordered && regular_file(line)) {
            paths.push_back(std::move(line));
        } else {
            // A special file can block until its writer supplies data.
            // Finish preceding reads before opening it or any later path.
            read_paths();
            ordered = true;
            batch.push_back(dock::read_ligand(line, protonation));
        }
        ++count;
        if (batch.size() + paths.size() == batch_size) flush();
    }
    read_paths();
    if (input.bad() || !input.eof()) throw std::runtime_error("cannot read " + source);
    if (!count) throw std::runtime_error(source + " contains no CCD file paths");
    flush();
}

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::cout << help;
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "fixed-dock " FIXED_DOCK_VERSION "\n";
        return 0;
    }
    try {
        using Clock = std::chrono::steady_clock;
        const auto elapsed = [](Clock::time_point from) {
            return std::chrono::duration<double>(Clock::now() - from).count();
        };
        auto options = parse(argc, argv);
        OutputPaths paths(options);
        const auto outputs = outputs_for(options, paths);
        std::optional<PoseStreamOutputs> pose_stream, candidate_stream;
        if (!options.candidates_output.empty()) {
            check_separate(options.output, options.candidates_output);
            if (fs::is_symlink(options.output) || fs::is_symlink(options.candidates_output)) {
                throw std::runtime_error("candidate and pose outputs must not be symlinks");
            }
            paths.check(options.candidates_output);
        }
        if (!options.candidates_directory.empty()) {
            check_separate(options.output_directory, options.candidates_directory);
            candidate_stream.emplace(options.candidates_directory, options.grid_cache);
        }
        if (!options.ligand_list.empty() && !options.output_directory.empty()) {
            pose_stream.emplace(options.output_directory, options.grid_cache);
        }
        const auto& batch_input = options.ligand_list.empty() ? options.ligand_batch : options.ligand_list;
        std::ifstream library;
        if (!batch_input.empty() && batch_input != "-") {
            library.open(batch_input, std::ios::binary);
            if (!library) throw std::runtime_error("cannot read " + batch_input.string());
        }
        const auto started = Clock::now();
        const auto receptor = dock::read_receptor(options.receptor, options.chain);
        std::optional<dock::PoseRanker> ranker;
        if (!options.pose_ranker.empty()) ranker.emplace(options.pose_ranker);
        std::vector<dock::Ligand> ligands;
        ligands.reserve(options.ligands.size());
        for (const auto& path : options.ligands) ligands.push_back(dock::read_ligand(path, options.protonation));
        std::optional<dock::PlacementGuide> guide;
        if (!options.guide.empty()) {
            guide = read_guide(options.guide, ligands.front());
            if (options.search.guide_score > 0 && guide->use_reference_torsions) {
                throw std::runtime_error("--guide-score requires a related-ligand FDGUIDE1 guide");
            }
        }
        const bool report_scores = !options.scores_output.empty();
        const bool scores_only = report_scores && !pose_stream;
        std::ostream& log = report_scores ? std::cerr : std::cout;
        log << std::fixed << std::setprecision(6) << "Preparation seconds " << elapsed(started) << '\n';
        const dock::Box box{*options.center, *options.size};
        const auto grid_start = Clock::now();
        const auto weights = options.score_weights.empty() ? std::nullopt
            : std::optional{dock::read_score_weights(options.score_weights)};
        const auto hotspots = options.hotspots.empty() ? std::vector<dock::Hotspot>{}
                                                       : dock::read_hotspots(options.hotspots);
        const auto hydration = options.hydration_sites.empty() ? std::vector<dock::HydrationSite>{}
                                                               : dock::read_hydration_sites(options.hydration_sites);
        if (options.search.hydration_weight > 0) options.search.hydration_sites = hydration;
        const auto contact_triplets = options.contact_triplets.empty() ? std::vector<dock::ContactTriplet>{}
            : dock::read_contact_triplets(options.contact_triplets);
        options.search.contact_triplets = contact_triplets;
        dock::Grid grid(receptor, box, options.spacing, options.grid_cache, weights, hotspots);
        if (options.prepare_maps) {
            const auto maps = grid.prepare_all(options.search.threads);
            log << "Prepared maps " << maps << " loaded " << grid.loaded_maps()
                << " stored " << grid.stored_maps() << '\n';
            return grid.loaded_maps() + grid.stored_maps() == maps ? 0 : 1;
        }
        std::optional<dock::TemplatePacking> packing;
        if (candidate_stream || !options.candidates_output.empty()) packing.emplace(grid);
        double grid_seconds = elapsed(grid_start);
        std::size_t maps = 0;
        if (!pose_stream && !options.output_directory.empty()) fs::create_directories(options.output_directory);
        std::ofstream scores_file;
        if (scores_only && options.scores_output != "-") {
            paths.check(options.scores_output);
            scores_file.open(options.scores_output);
            if (!scores_file) throw std::runtime_error("cannot write " + options.scores_output.string());
        }
        std::ostream& scores = options.scores_output == "-" ? std::cout : scores_file;
        if (report_scores) {
            scores << "index\tligand\theavy_atoms\tscore";
            if (pose_stream) scores << "\tposes";
            if (!(scores << '\n' << std::flush)) {
                throw std::runtime_error("cannot write score table");
            }
            scores << std::setprecision(std::numeric_limits<float>::max_digits10);
        }
        struct Run {
            std::size_t poses{};
            float best{};
            double seconds{};
        };
        bool failed = false;
        std::size_t processed = 0;
        const auto run_batch = [&](std::span<const dock::Ligand> batch,
                                   std::span<const fs::path> batch_outputs, bool balance = false) {
            const auto preparing = Clock::now();
            maps += grid.prepare(batch, options.search.threads);
            grid_seconds += elapsed(preparing);
            if (batch_input.empty()) log << "Grid seconds " << grid_seconds << '\n';

            std::vector<Run> runs(batch.size());
            const unsigned count = static_cast<unsigned>(batch.size());
            const unsigned simultaneous = std::min(count, options.search.threads);
            auto search_options = options.search;
            search_options.threads /= simultaneous;
            if (scores_only) search_options.modes = 1;
            // Start larger ligands first. Score rows retain the input positions.
            std::vector<unsigned> jobs;
            if (balance && count > simultaneous) {
                jobs.resize(count);
                for (unsigned i = 0; i < count; ++i) jobs[i] = i;
                std::stable_sort(jobs.begin(), jobs.end(), [&](unsigned i, unsigned j) {
                    return batch[i].heavy_atoms.size() > batch[j].heavy_atoms.size();
                });
            }
            dock::parallel_for(count, simultaneous, [&](unsigned job) {
                const auto i = jobs.empty() ? job : jobs[job];
                const auto search_start = Clock::now();
                std::vector<dock::Result> candidates;
                auto* pool = (packing || ranker) ? &candidates : nullptr;
                auto results = guide ? dock::search_guided(grid, box, batch[i], search_options, *guide, pool)
                                     : dock::search(grid, box, batch[i], search_options, pool);
                if (ranker) {
                    const auto ranked = ranker->rank(receptor, batch[i], candidates, search_options.modes);
                    results.clear();
                    for (auto j : ranked.indices) results.push_back(candidates[j]);
                }
                const double seconds = elapsed(search_start);
                if (results.empty()) return;
                if (packing) {
                    dock::relax_hydrogens(batch[i], batch[i].hydrogen_rotors, candidates);
                    const auto terms = packing->scores(batch[i], candidates);
                    if (candidate_stream) candidate_stream->write(batch_outputs[i], batch[i], candidates, terms);
                    else dock::write_poses(options.candidates_output, batch[i], candidates, terms);
                }
                if (!scores_only) {
                    dock::relax_hydrogens(batch[i], batch[i].hydrogen_rotors, results);
                    if (pose_stream) pose_stream->write(batch_outputs[i], batch[i], results);
                    else dock::write_poses(batch_outputs[i], batch[i], results);
                }
                runs[i] = {results.size(), results.front().score, seconds};
            });
            for (unsigned i = 0; i < count; ++i) {
                const auto& run = runs[i];
                const auto& ligand = batch[i];
                if (report_scores) {
                    scores << processed + i + 1 << '\t' << ligand.id << '\t'
                           << ligand.heavy_atoms.size() << '\t';
                    if (run.poses) scores << run.best;
                    else scores << "NA";
                    if (pose_stream) scores << '\t' << run.poses;
                    scores << '\n';
                } else if (run.poses) {
                    log << "Ligand " << ligand.id << " rotors " << ligand.torsions.size()
                        << " poses " << run.poses << (ranker ? " first energy " : " best ") << run.best
                        << " search seconds " << run.seconds << " output " << batch_outputs[i].string() << '\n';
                }
                if (!run.poses) {
                    std::cerr << "fixed-dock: no pose fit inside the box for ligand " << ligand.id
                              << " (input " << processed + i + 1 << ")\n";
                    failed = true;
                }
            }
            processed += count;
            if (report_scores && !(scores << std::flush)) throw std::runtime_error("cannot write score table");
        };
        if (batch_input.empty()) {
            run_batch(ligands, outputs);
        } else {
            constexpr std::size_t batch_size = 128;
            const auto source = batch_input == "-" ? "standard input" : batch_input.string();
            auto& input = batch_input == "-" ? std::cin : library;
            if (!options.ligand_list.empty()) {
                // Streams must parse each path immediately. A writer may be
                // waiting for an error before sending the rest of its batch.
                const unsigned readers = options.search.threads > 1 && batch_input != "-" &&
                    regular_file(batch_input) ? std::min(4u, options.search.threads) : 1u;
                read_ligand_list(input, source, batch_size, readers, options.protonation,
                    pose_stream ? &*pose_stream : nullptr,
                    candidate_stream ? &*candidate_stream : nullptr,
                    [&](std::span<const dock::Ligand> batch, bool balance) {
                        std::vector<fs::path> pose_outputs;
                        if (pose_stream) {
                            for (std::size_t i = 0; i < batch.size(); ++i) {
                                pose_outputs.push_back(pose_stream->path_for(processed + i + 1));
                            }
                        }
                        run_batch(batch, pose_outputs, balance);
                    });
            } else {
                dock::read_ligand_batches(input, source, batch_size, [&](std::span<const dock::Ligand> batch) {
                    std::vector<fs::path> pose_outputs;
                    if (!scores_only) {
                        for (std::size_t i = 0; i < batch.size(); ++i) {
                            pose_outputs.push_back(paths.streamed_pose(options.output_directory, processed + i + 1));
                        }
                    }
                    run_batch(batch, pose_outputs);
                }, options.protonation);
            }
            log << "Grid seconds " << grid_seconds << " maps " << maps << '\n';
        }
        if (scores_file.is_open()) {
            scores_file.close();
            if (!scores_file) throw std::runtime_error("cannot close " + options.scores_output.string());
        }
        if (report_scores) log << "Processed ligands " << processed << '\n';
        if (!options.grid_cache.empty()) {
            log << "Grid cache loaded maps " << grid.loaded_maps() << " stored maps " << grid.stored_maps() << '\n';
        }
        return failed ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "fixed-dock: " << error.what() << '\n';
        return 1;
    }
}
