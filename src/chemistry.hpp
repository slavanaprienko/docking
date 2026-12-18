#pragma once

#include "dock.hpp"

namespace dock {

struct ChemicalAtom {
    Vec position;
    std::string name, element, residue;
    int charge{};
    bool aromatic{};
};

struct Bond {
    unsigned a, b, order;
    bool aromatic;
};

bool metal_element(const std::string& element);
std::vector<Atom> prepare_receptor(std::span<const ChemicalAtom> input);
Ligand prepare_ligand(std::string id, std::span<const ChemicalAtom> input,
                      std::span<const Bond> bonds,
                      LigandProtonation protonation = LigandProtonation::infer);

} // namespace dock
