#include "pose_ranker.hpp"
#include "pose_contacts.hpp"

#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace dock {
namespace {

constexpr unsigned contacts = 81;
constexpr unsigned context_start = 4 + 2 * contacts;
constexpr unsigned feature_count = context_start + 29;
using Features = PoseFeatures;
static_assert(Features{}.size() == feature_count);
using Order = std::vector<unsigned>;

// Training archives store contacts and within-pool statistics in binary16.
// Round normal and subnormal values on the same grid without requiring
// a platform-specific half-precision type.
float archived(double value) {
    const float x = static_cast<float>(value);
    if (!std::isfinite(x) || std::abs(x) > 65504)
        throw std::runtime_error("pose feature outside the supported range");
    if (x == 0) return 0;
    const int step = std::max(-24, std::ilogb(x) - 10);
    return std::scalbn(std::nearbyint(std::scalbn(x, -step)), step);
}

Order sorted(unsigned n, const auto& less) {
    Order indices(n);
    std::iota(indices.begin(), indices.end(), 0u);
    std::stable_sort(indices.begin(), indices.end(), less);
    return indices;
}

struct Standardize {
    double center, scale;

    Standardize(std::span<const unsigned> reference, const auto& read, double floor = .01) {
        double total = 0;
        for (auto i : reference) total += read(i);
        center = total / reference.size();
        double sum = 0;
        for (auto i : reference) {
            const double delta = read(i) - center;
            sum += delta * delta;
        }
        scale = std::max(floor, std::sqrt(sum / reference.size()));
    }

    float operator()(double value) const { return static_cast<float>((value - center) / scale); }
};

struct Pool {
    std::vector<Result> poses;
    Order sources;
    Order lookup;
    std::vector<Vec> centers;
    std::vector<Vec> heavy;
    unsigned width;

    Pool(const Ligand& ligand, std::span<const Result> input)
        : width(static_cast<unsigned>(ligand.heavy_atoms.size())) {
        if (!width) throw std::runtime_error("cannot rank poses without heavy atoms");
        std::unordered_map<std::string, unsigned> seen;
        heavy.reserve(input.size() * width);
        for (unsigned i = 0; i < input.size(); ++i) {
            const auto& pose = input[i];
            if (!std::isfinite(pose.score)) throw std::runtime_error("nonfinite pose energy");
            std::string key;
            key.reserve(width * 3 * sizeof(float));
            for (const auto atom : ligand.heavy_atoms) {
                const auto p = pose.coordinates.at(atom);
                for (float x : {p.x, p.y, p.z}) {
                    if (!std::isfinite(x)) throw std::runtime_error("nonfinite pose coordinate");
                    if (x == 0) x = 0; // Coalesce signed zeros.
                    key.append(reinterpret_cast<const char*>(&x), sizeof x);
                }
            }
            const auto [where, fresh] = seen.emplace(std::move(key), poses.size());
            lookup.push_back(where->second);
            if (!fresh) continue;
            sources.push_back(i);
            poses.push_back(pose);
            Vec sum{};
            const auto first = pose.coordinates[ligand.heavy_atoms.front()];
            for (const auto atom : ligand.heavy_atoms) {
                const auto p = pose.coordinates[atom];
                sum += p - first;
                heavy.push_back(p);
            }
            centers.push_back(first + sum * (1.f / width));
        }
    }

    // Coordinates are already in the receptor frame. Do not superpose them.
    double squared_distance(unsigned i, unsigned j) const {
        const Vec* a = heavy.data() + std::size_t(i) * width;
        const Vec* b = heavy.data() + std::size_t(j) * width;
        double sum = 0;
        for (unsigned k = 0; k < width; ++k) {
            const auto d = a[k] - b[k];
            sum += dot(d, d);
        }
        return sum / width;
    }

    double radius(unsigned i) const {
        double sum = 0;
        for (unsigned k = 0; k < width; ++k) {
            const auto d = heavy[std::size_t(i) * width + k] - centers[i];
            sum += dot(d, d);
        }
        return std::sqrt(sum / width);
    }

    Order by_energy() const {
        return sorted(static_cast<unsigned>(poses.size()),
                      [&](auto a, auto b) { return poses[a].score < poses[b].score; });
    }
};

struct Neighborhood {
    double mass{}, weighted{}, energy{};
    unsigned count{};

    void add(double weight, double probability, double relative_energy, bool inside) {
        mass += weight;
        weighted += weight * probability;
        energy += weight * relative_energy;
        count += inside;
    }
};

template <std::size_t N>
struct Support {
    std::array<Neighborhood, N> neighbors{};
    double nearest = 256, to_best = 400;

    void write(float* dest, double energy) const {
        *dest++ = archived(std::sqrt(nearest));
        *dest++ = archived(std::sqrt(to_best));
        for (const auto& x : neighbors) {
            *dest++ = archived(std::log1p(x.mass));
            *dest++ = archived(std::log1p(100 * x.weighted));
            *dest++ = archived((x.energy - x.mass * energy) / (1 + x.mass));
            *dest++ = archived(std::log1p(x.count));
        }
    }
};

// Estimate how often independent starts reached a neighborhood. Accumulate
// both directions once per pair instead of storing a dense distance matrix.
void add_context(const Pool& pool, unsigned best, std::vector<Features>& rows) {
    const unsigned n = static_cast<unsigned>(rows.size());
    std::vector<double> energy(n), probability(n);
    for (unsigned i = 0; i < n; ++i) {
        energy[i] = std::clamp(pool.poses[i].score - pool.poses[best].score, 0.f, 100.f);
        probability[i] = std::exp(-energy[i] / 3.75);
    }
    const double total = std::accumulate(probability.begin(), probability.end(), 0.);
    for (auto& p : probability) p /= total;

    std::vector<Support<4>> poses(n);
    std::vector<Support<2>> centers(n);
    poses[best].to_best = centers[best].to_best = 0;
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned j = 0; j < i; ++j) {
            const auto accumulate = [&](auto& records, const auto& radii, double d2) {
                auto& a = records[i];
                auto& b = records[j];
                a.nearest = std::min(a.nearest, d2);
                b.nearest = std::min(b.nearest, d2);
                if (j == best) a.to_best = std::min(400., d2);
                if (i == best) b.to_best = std::min(400., d2);
                for (unsigned k = 0; k < radii.size(); ++k) {
                    const auto r2 = radii[k] * radii[k];
                    const double w = std::exp(-.5 * d2 / r2);
                    a.neighbors[k].add(w, probability[j], energy[j], d2 < r2);
                    b.neighbors[k].add(w, probability[i], energy[i], d2 < r2);
                }
            };
            const Vec d = pool.centers[i] - pool.centers[j];
            accumulate(poses, std::array{.6, 1.4, 2.5, 4.0}, pool.squared_distance(i, j));
            accumulate(centers, std::array{1.2, 2.5}, dot(d, d));
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        poses[i].write(rows[i].data() + context_start, energy[i]);
        centers[i].write(rows[i].data() + context_start + 18, energy[i]);
        rows[i].back() = archived(pool.radius(i));
    }
}

std::vector<Features> describe(std::span<const Atom> receptor, const Ligand& ligand,
                               const Pool& pool, std::span<const unsigned> order) {
    const unsigned n = static_cast<unsigned>(order.size());
    const auto reference = order.first(std::min(n, std::max(10u, n / 5)));
    const auto energy = [&](unsigned i) { return pool.poses[i].score; };
    Standardize energy_scale(reference, energy, .5);
    const auto middle = reference.size() / 2;
    energy_scale.center = .5 * (energy(reference[middle]) + energy(reference[(reference.size() - 1) / 2]));
    const auto values = pose_contacts(receptor, ligand, pool.poses);
    std::vector<Features> rows(n);
    const auto size = static_cast<float>(pool.width);
    for (unsigned i = 0; i < n; ++i) {
        auto& row = rows[i];
        row[0] = size;
        row[1] = energy(i) / std::sqrt(size);
        row[2] = energy(i) - energy(order.front());
        row[3] = energy_scale(energy(i));
        for (unsigned j = 0; j < contacts; ++j) row[4 + j] = archived(values[i][j]);
    }
    for (unsigned j = 0; j < contacts; ++j) {
        const Standardize normalize(reference, [&](unsigned i) { return rows[i][4 + j]; });
        for (auto& row : rows) row[4 + contacts + j] = std::clamp(normalize(row[4 + j]), -8.f, 8.f);
    }
    add_context(pool, order.front(), rows);
    return rows;
}

// Find representatives that cover different high-scoring neighborhoods.
// Repeated refinements near a single minimum are correlated, so temper
// their contribution before computing each pose's remaining coverage.
Order representatives(const Pool& pool, std::span<const float> evidence,
                      std::span<const float> preference, unsigned modes) {
    const auto n = static_cast<unsigned>(pool.poses.size());
    auto best = sorted(n, [&](auto a, auto b) { return preference[a] > preference[b]; });
    auto mass = sorted(n, [&](auto a, auto b) { return evidence[a] > evidence[b]; });
    best.resize(std::min(n, 128u));
    mass.resize(std::min(n, 248u));
    best.insert(best.end(), mass.begin(), mass.end());
    std::sort(best.begin(), best.end());
    best.erase(std::unique(best.begin(), best.end()), best.end());
    const auto k = static_cast<unsigned>(best.size());
    const auto count = std::min(n, modes);
    const double peak = evidence[mass.front()];
    const double top = *std::max_element(preference.begin(), preference.end());
    std::vector<double> residual(k), favor(k), kernel(k * k);
    std::vector<bool> available(k, true);
    constexpr double width = 1.32, radius = 1.45;
    const double threshold = std::exp(-.5 * radius * radius / (width * width));
    for (unsigned i = 0; i < k; ++i) {
        const auto a = best[i];
        double density = 0;
        for (unsigned j = 0; j < k; ++j) {
            const double d2 = pool.squared_distance(a, best[j]);
            kernel[i * k + j] = std::exp(-.5 * d2 / (width * width));
            density += std::exp(-.5 * d2 / (.75 * .75));
        }
        const double relative = evidence[a] - peak;
        residual[i] = std::exp(std::max(-40., 1.25 * relative)) / std::pow(density, .55);
        favor[i] = std::exp(.28 * relative + .3 * (preference[a] - top));
    }
    Order result;
    while (result.size() < count) {
        double maximum = -1;
        unsigned pick = k;
        for (unsigned i = 0; i < k; ++i) {
            if (!available[i]) continue;
            const auto row = kernel.data() + i * k;
            const auto gain = favor[i] * std::inner_product(row, row + k, residual.begin(), 0.);
            if (gain > maximum) {
                maximum = gain;
                pick = i;
            }
        }
        if (pick == k) break;
        result.push_back(best[pick]);
        for (unsigned j = 0; j < k; ++j) {
            const auto overlap = kernel[pick * k + j];
            residual[j] *= 1 - overlap;
            if (overlap > threshold) available[j] = false;
        }
    }
    // A narrow pocket may contain fewer distinct minima than requested.
    if (result.size() < count) {
        const auto order = sorted(n, [&](auto a, auto b) { return evidence[a] > evidence[b]; });
        std::vector<bool> retained(n);
        for (auto i : result) retained[i] = true;
        for (auto i : order) {
            if (result.size() == count) break;
            if (!retained[i]) result.push_back(i);
        }
    }
    return result;
}

} // namespace

std::vector<PoseFeatures> pose_features(std::span<const Atom> receptor, const Ligand& ligand,
                                        std::span<const Result> candidates) {
    if (candidates.empty()) return {};
    const Pool pool(ligand, candidates);
    auto features = describe(receptor, ligand, pool, pool.by_energy());
    if (features.size() == candidates.size()) return features;
    std::vector<PoseFeatures> expanded;
    expanded.reserve(candidates.size());
    for (auto i : pool.lookup) expanded.push_back(features[i]);
    return expanded;
}

// The prefix format has no user-controlled offsets or executable code.
// Each split stores a left subtree followed by a right subtree.
void PoseRanker::read_node(std::istream& input, Tree& tree, unsigned depth) {
    if (depth > 12 || tree.size() >= 255) throw std::runtime_error("pose tree exceeds limits");
    char type{};
    unsigned feature = feature_count;
    double value{};
    if (!(input >> type) || (type != 'S' && type != 'L') ||
        (type == 'S' && (!(input >> feature) || feature >= feature_count)) ||
        !(input >> value) || !std::isfinite(value) || std::abs(value) > 1e8)
        throw std::runtime_error("invalid pose tree node");
    const auto index = tree.size();
    tree.push_back({value, feature, 0});
    if (type == 'L') return;
    read_node(input, tree, depth + 1);
    tree[index].right = static_cast<unsigned>(tree.size());
    read_node(input, tree, depth + 1);
}

PoseRanker::PoseRanker(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read pose ranker " + path.string());
    std::string word;
    if (!(input >> std::setw(16) >> word) || word != "FDPOSE1")
        throw std::runtime_error("expected an FDPOSE1 pose ranker");
    constexpr std::array names{"binary", "rank", "density"};
    for (unsigned i = 0; i < forests_.size(); ++i) {
        unsigned count{};
        if (!(input >> std::setw(16) >> word >> count) || word != names[i] || !count || count > 512)
            throw std::runtime_error("invalid pose ranker forest");
        forests_[i].resize(count);
        for (auto& tree : forests_[i]) read_node(input, tree, 0);
    }
    input >> std::ws;
    if (!input.eof() || input.bad()) throw std::runtime_error("unexpected trailing pose ranker data");
}

std::array<float, 3> PoseRanker::predict(std::span<const float> features) const {
    std::array<float, 3> scores;
    for (unsigned i = 0; i < forests_.size(); ++i) {
        double sum = 0;
        for (const auto& tree : forests_[i]) {
            unsigned index = 0;
            while (tree[index].feature != feature_count) {
                const auto& node = tree[index];
                index = features[node.feature] <= node.value ? index + 1 : node.right;
            }
            sum += tree[index].value;
        }
        scores[i] = static_cast<float>(sum);
    }
    return scores;
}

PoseRanking PoseRanker::rank(std::span<const Atom> receptor, const Ligand& ligand,
                            std::span<const Result> candidates, unsigned modes) const {
    if (candidates.empty() || !modes) return {};
    const Pool pool(ligand, candidates);
    const auto energy = [&](unsigned i) { return pool.poses[i].score; };
    const auto n = static_cast<unsigned>(pool.poses.size());
    const auto order = pool.by_energy();
    const auto rows = describe(receptor, ligand, pool, order);
    std::vector<std::array<float, 3>> predictions(n);
    for (unsigned i = 0; i < n; ++i) predictions[i] = predict(rows[i]);
    const std::span reference(order.data(), std::min(n, std::max(20u, n / 5)));
    for (unsigned j = 0; j < 3; ++j) {
        const Standardize normalize(reference, [&](unsigned i) { return predictions[i][j]; });
        for (auto& p : predictions) p[j] = normalize(p[j]);
    }
    const Standardize normalize(reference, energy);
    std::vector<float> evidence(n), preference(n);
    for (unsigned i = 0; i < n; ++i) {
        const auto [binary, rank, density] = predictions[i];
        evidence[i] = .5f * (binary + rank);
        preference[i] = evidence[i] + .3f * (density - normalize(energy(i)));
    }
    PoseRanking output;
    for (auto i : representatives(pool, evidence, preference, modes)) output.indices.push_back(pool.sources[i]);
    for (const auto i : pool.lookup) {
        output.evidence.push_back(evidence[i]);
        output.preference.push_back(preference[i]);
    }
    return output;
}

} // namespace dock
