// Native prepared-atom typing for the rigid adjustment features.
#include "rigid_api.hpp"
#include "chemistry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

namespace {
constexpr std::size_t stride = 11;
thread_local std::array<char, 1024> last{};

int fail(const char* message) {
    std::snprintf(last.data(), last.size(), "%s", message);
    return 1;
}

void properties(double* out, const dock::Atom& atom) {
    const auto chemistry = dock::chemistry(atom.type);
    out[3] = atom.polar_axis.x;
    out[4] = atom.polar_axis.y;
    out[5] = atom.polar_axis.z;
    out[6] = chemistry.radius;
    out[7] = chemistry.hydrophobic;
    out[8] = chemistry.donor;
    out[9] = chemistry.acceptor;
    out[10] = chemistry.charge;
}
}

FD_RIGID_API int fixed_dock_rigid_abi() {
    return 1;
}

FD_RIGID_API const char* fixed_dock_rigid_error() {
    return last.data();
}

FD_RIGID_API int fixed_dock_rigid_receptor_props(
    std::size_t count, const char* const* names, const char* const* elements,
    const char* const* residues, double* rows
) {
    if (!count || !names || !elements || !residues || !rows)
        return fail("Missing receptor atom rows");
    try {
        std::vector<dock::ChemicalAtom> atoms;
        atoms.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const auto* position = rows + stride * index;
            if (!names[index] || !elements[index] || !residues[index])
                return fail("Missing receptor atom identity");
            const dock::Vec xyz{float(position[0]), float(position[1]), float(position[2])};
            if (!std::isfinite(xyz.x) || !std::isfinite(xyz.y) || !std::isfinite(xyz.z))
                return fail("Receptor coordinate exceeds native precision range");
            atoms.push_back({xyz, names[index], elements[index], residues[index], 0, false});
        }
        const auto receptor = dock::prepare_receptor(atoms);
        if (receptor.size() != count) return fail("Unexpected protein atom removal");
        for (std::size_t index = 0; index < count; ++index)
            properties(rows + stride * index, receptor[index]);
        return 0;
    } catch (const std::exception& exc) {
        return fail(exc.what());
    } catch (...) {
        return fail("Unknown receptor typing error");
    }
}

FD_RIGID_API int fixed_dock_rigid_ligand_props(
    const char* path, std::size_t count, const char* const* names, double* rows
) {
    if (!path || !count || !names || !rows) return fail("Missing ligand atom rows");
    try {
        const auto ligand = dock::read_ligand(path);
        if (ligand.heavy_atoms.size() != count) return fail("Ligand heavy count disagrees");
        for (std::size_t index = 0; index < count; ++index) {
            const auto atom = ligand.heavy_atoms[index];
            if (!names[index] || ligand.names[atom] != names[index])
                return fail("Ligand heavy order disagrees");
            properties(rows + stride * index, ligand.atoms[atom]);
        }
        return 0;
    } catch (const std::exception& exc) {
        return fail(exc.what());
    } catch (...) {
        return fail("Unknown ligand typing error");
    }
}
