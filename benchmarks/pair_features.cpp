#include "pair_field.hpp"
#include "native_interaction.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <unordered_map>

namespace {

using Cell = std::array<int, 3>;

Cell cell(dock::Vec point) {
    Cell result;
    const std::array position{point.x, point.y, point.z};
    for (unsigned i = 0; i < position.size(); ++i) {
        const double bin = std::floor(static_cast<double>(position[i]) / dock::pair_field::cutoff);
        if (!std::isfinite(bin) || bin <= std::numeric_limits<int>::min() || bin >= std::numeric_limits<int>::max())
            throw std::runtime_error("invalid coordinates for spatial bins");
        result[i] = static_cast<int>(bin);
    }
    return result;
}

struct CellHash {
    std::size_t operator()(const Cell& key) const {
        std::size_t hash = 0;
        for (const auto value : key) hash = hash * 1000003u ^ std::hash<int>{}(value);
        return hash;
    }
};

class ReceptorBins {
public:
    explicit ReceptorBins(std::span<const dock::Atom> receptor) {
        for (const auto& atom : receptor) bins_[cell(atom.position)].push_back(&atom);
    }

    template<class Contact>
    void visit(dock::Vec point, float minimum_squared, const Contact& contact) const {
        const auto location = cell(point);
        for (int z = -1; z <= 1; ++z) {
            for (int y = -1; y <= 1; ++y) {
                for (int x = -1; x <= 1; ++x) {
                    const auto bin = bins_.find({location[0] + x, location[1] + y, location[2] + z});
                    if (bin == bins_.end()) continue;
                    for (const auto* atom : bin->second) {
                        const auto delta = point - atom->position;
                        const float squared = delta.x * delta.x + (delta.y * delta.y + delta.z * delta.z);
                        if (squared < minimum_squared
                            || squared >= dock::pair_field::cutoff * dock::pair_field::cutoff) continue;
                        contact(*atom, delta, squared, std::sqrt(squared));
                    }
                }
            }
        }
    }

private:
    std::unordered_map<Cell, std::vector<const dock::Atom*>, CellHash> bins_;
};

} // namespace

int main(int argc, char** argv) {
    try {
        constexpr auto usage = "usage: docking-pair-features RECEPTOR.cif LIGAND.cif [CHAIN] [--native-energy]";
        if (argc < 3 || argc > 5) throw std::runtime_error(usage);
        bool native = false, chain_seen = false;
        std::string chain;
        for (int i = 3; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--native-energy" && !native) native = true;
            else if (!chain_seen && std::string_view(argv[i]) != "--native-energy") {
                chain = argv[i];
                chain_seen = true;
            } else throw std::runtime_error(usage);
        }
        const auto receptor = dock::read_receptor(argv[1], chain);
        const auto ligand = dock::read_ligand(argv[2]);
        if (ligand.heavy_atoms.empty()) throw std::runtime_error("ligand has no heavy atoms");
        const ReceptorBins bins(receptor);

        std::string token;
        std::size_t count{};
        if (!(std::cin >> token)) throw std::runtime_error("expected pose count on standard input");
        const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), count);
        if (error != std::errc{} || end != token.data() + token.size() || !count)
            throw std::runtime_error("expected positive pose count on standard input");

        namespace field = dock::pair_field;
        static_assert(field::cutoff == dock::native_interaction::cutoff);
        constexpr float feature_minimum = field::minimum_distance * field::minimum_distance;
        std::array<std::array<bool, dock::type_count>, dock::type_count> complementary{};
        for (unsigned i = 0; i < dock::type_count; ++i) {
            for (unsigned j = 0; j < dock::type_count; ++j)
                complementary[i][j] = field::complementary(static_cast<dock::Type>(i), static_cast<dock::Type>(j));
        }
        std::vector<double> sums(field::width);
        std::vector<unsigned> touched;
        const auto add = [&](unsigned index, float value) {
            if (value == 0) return;
            if (sums[index] == 0) touched.push_back(index);
            sums[index] += value;
        };

        std::cout << "WIDTH " << field::width << ' ' << ligand.heavy_atoms.size();
        if (native) std::cout << " NATIVE1";
        std::cout << '\n' << std::setprecision(9);
        for (std::size_t pose = 0; pose < count; ++pose) {
            double native_energy = 0;
            for (const auto heavy : ligand.heavy_atoms) {
                dock::Vec point;
                if (!(std::cin >> point.x >> point.y >> point.z) || !std::isfinite(point.x)
                    || !std::isfinite(point.y) || !std::isfinite(point.z))
                    throw std::runtime_error("expected finite XYZ coordinates for every heavy atom");
                const auto type = ligand.atoms[heavy].type;
                float native_atom = 0, strongest = 0;
                bins.visit(point, native ? 0.0f : feature_minimum,
                           [&](const dock::Atom& site, dock::Vec delta, float squared, float distance) {
                    // Continuous native interaction at the actual atom position,
                    // including collisions below the residual basis and saturated
                    // receptor-directed H bonding. Grid interpolation is omitted.
                    if (native) {
                        const auto pair = dock::native_interaction::interaction(type, site.type, distance);
                        native_atom += pair.base;
                        if (squared >= 3.8f && squared <= 17.0f && pair.hydrogen_bond != 0) {
                            const auto bond = pair.hydrogen_bond * field::alignment(site.polar_axis, delta, distance);
                            native_atom += .2f * bond;
                            strongest = std::min(strongest, bond);
                        }
                    }
                    if (squared < feature_minimum) return;
                    const auto basis = field::radial(distance);
                    const auto offset = field::index(type, site.type, site.role, 0, basis.first);
                    add(offset, basis.first_weight);
                    if (basis.next_weight != 0) add(offset + 1, basis.next_weight);
                    if (complementary[dock::type_index(type)][dock::type_index(site.type)]) {
                        const auto angular = field::alignment(site.polar_axis, delta, distance);
                        add(offset + field::knot_count, basis.first_weight * angular);
                        if (basis.next_weight != 0) add(offset + field::knot_count + 1, basis.next_weight * angular);
                    }
                });
                if (native) native_energy += native_atom + .8f * strongest;
            }
            std::ranges::sort(touched);
            if (native) std::cout << native_energy << ' ';
            std::cout << touched.size();
            for (const auto index : touched) {
                std::cout << ' ' << index << ':' << sums[index];
                sums[index] = 0;
            }
            std::cout << '\n';
            touched.clear();
        }
        std::cin >> std::ws;
        if (!std::cin.eof() || std::cin.bad()) throw std::runtime_error("unexpected trailing pose data");
        if (!std::cout.flush()) throw std::runtime_error("could not write pair features");
    } catch (const std::exception& error) {
        std::cerr << "docking-pair-features: " << error.what() << '\n';
        return 1;
    }
}
