"""Conservative aromatic nitrogen tautomer enumeration for a prepared ligand."""

from collections import Counter
from dataclasses import dataclass
from uuid import uuid4

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


@dataclass(frozen=True)
class RingResult:
    states: tuple[Chem.Mol, ...]
    diagnostics: dict


def _canonical(mol):
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)


def _atoms(mol):
    return tuple((a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsAromatic(), a.GetIsotope(),
                  a.GetNumRadicalElectrons(), a.GetAtomMapNum()) for a in mol.GetAtoms())


def _bonds(mol):
    return tuple(sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                         max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), b.GetBondType(),
                         b.GetIsAromatic()) for b in mol.GetBonds()))


def _stereo(mol):
    atoms = tuple(a.GetChiralTag() for a in mol.GetAtoms())
    bonds = tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetStereo(),
                          tuple(b.GetStereoAtoms()), b.GetBondDir())
                         for b in mol.GetBonds()
                         if b.GetStereo() != Chem.BondStereo.STEREONONE
                         or b.GetBondDir() != Chem.BondDir.NONE))
    groups = tuple(sorted((g.GetGroupType(), tuple(a.GetIdx() for a in g.GetAtoms()))
                          for g in mol.GetStereoGroups()))
    candidates = tuple(sorted((str(s.type), str(s.specified), s.centeredOn, str(s.descriptor),
                               tuple(s.controllingAtoms))
                              for s in Chem.FindPotentialStereo(mol)))
    assigned = Chem.Mol(mol)
    Chem.AssignStereochemistry(assigned, cleanIt=True, force=True)
    cip = tuple(a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else None
                for a in assigned.GetAtoms())
    return atoms, bonds, groups, candidates, cip


def _ring_labels(mol):
    graph = [[] for _ in mol.GetAtoms()]
    for bond in mol.GetBonds():
        if bond.GetIsAromatic() and bond.IsInRing():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            graph[a].append(b)
            graph[b].append(a)
    labels = {}
    for start, edges in enumerate(graph):
        if not edges or start in labels:
            continue
        stack = [start]
        labels[start] = start
        while stack:
            i = stack.pop()
            for j in graph[i]:
                if j not in labels:
                    labels[j] = start
                    stack.append(j)
    return labels


def _hydrogens(mol):
    return tuple(a.GetTotalNumHs() for a in mol.GetAtoms())


def _h_storage(atom):
    return atom.GetNumExplicitHs(), atom.GetNumImplicitHs(), atom.GetNoImplicit()


def _enumerator_stereo(initial, proposed):
    """Ignore an unassigned marker added to a terminal carbonyl during enumeration.

    The oxygen has no other substituent, so E/Z is impossible. The untouched
    parent and the reconstructed state still undergo full stereo comparison.
    """
    result = proposed
    for bond in proposed.GetBonds():
        if (bond.GetBondType() != Chem.BondType.DOUBLE
                or bond.GetStereo() != Chem.BondStereo.STEREOANY
                or bond.GetBondDir() != Chem.BondDir.NONE or tuple(bond.GetStereoAtoms())):
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() == 8:
            a, b = b, a
        if (a.GetAtomicNum() != 6 or b.GetAtomicNum() != 8 or b.GetDegree() != 1
                or b.GetFormalCharge() != 0 or b.GetTotalNumHs() != 0):
            continue
        original = initial.GetBondBetweenAtoms(a.GetIdx(), b.GetIdx())
        if (original is None or original.GetBondType() != Chem.BondType.DOUBLE
                or original.GetStereo() != Chem.BondStereo.STEREONONE
                or original.GetBondDir() != Chem.BondDir.NONE):
            continue
        if result is proposed:
            result = Chem.Mol(proposed)
        result.GetBondWithIdx(bond.GetIdx()).SetStereo(Chem.BondStereo.STEREONONE)
    return _stereo(result)


def _edit(initial, proposed, identity, atoms, bonds, stereo, hydrogens, rings):
    if (proposed.GetNumAtoms() != len(atoms)
            or any(not atom.HasProp(identity) or atom.GetIntProp(identity) != i
                   for i, atom in enumerate(proposed.GetAtoms()))):
        return None, "atom_index"
    if _atoms(proposed) != atoms:
        return None, "atom_properties"
    if _bonds(proposed) != bonds:
        return None, "bond_graph"
    moved = _hydrogens(proposed)
    delta = [(i, after - before) for i, (before, after) in
             enumerate(zip(hydrogens, moved, strict=True)) if before != after]
    if len(delta) != 2 or sorted(change for _, change in delta) != [-1, 1]:
        return None, "hydrogen_count" if delta else "parent_equivalent"
    for i, _ in delta:
        atomic_number, charge, aromatic, *_ = atoms[i]
        if atomic_number != 7 or charge != 0 or not aromatic or i not in rings:
            return None, "non_ring_nitrogen_transfer"
    i, j = (index for index, _ in delta)
    if rings[i] != rings[j]:
        return None, "different_ring_system"
    if any({hydrogens[k], moved[k]} != {0, 1} for k in (i, j)):
        return None, "unsupported_nitrogen_hydrogens"
    if any(_h_storage(a) != _h_storage(initial.GetAtomWithIdx(k))
           for k, a in enumerate(proposed.GetAtoms()) if k not in (i, j)):
        return None, "hydrogen_representation"
    if _enumerator_stereo(initial, proposed) != stereo:
        return None, "stereo"
    # Edit only the two sites on the original graph. Conformers and all other
    # atom/bond/molecule properties come from the parent, not the enumerator.
    state = Chem.Mol(initial)
    for site in (i, j):
        atom = state.GetAtomWithIdx(site)
        atom.SetNumExplicitHs(moved[site])
        atom.SetNoImplicit(True)
    try:
        Chem.SanitizeMol(state)
        if (_atoms(state) != atoms or _bonds(state) != bonds
                or _hydrogens(state) != moved or _stereo(state) != stereo
                or any(_h_storage(a) != _h_storage(initial.GetAtomWithIdx(k))
                       for k, a in enumerate(state.GetAtoms()) if k not in (i, j))):
            return None, "reconstructed_graph"
    except (ValueError, RuntimeError):
        return None, "reconstruction_failed"
    return state, None


def enumerate_ring(parent, limit=8, max_tautomers=128):
    """Return the unchanged parent and conservative same-ring aromatic N-transfer states."""
    if type(limit) is not int or type(max_tautomers) is not int or min(limit, max_tautomers) < 1:
        raise ValueError("Limits must be positive integers")
    if (not isinstance(parent, Chem.Mol) or not parent.GetNumAtoms()
            or len(Chem.GetMolFrags(parent)) != 1 or parent.NeedsUpdatePropertyCache()
            or any(a.GetAtomicNum() <= 1 or a.HasQuery() for a in parent.GetAtoms())
            or any(b.HasQuery() for b in parent.GetBonds())):
        raise ValueError("Expected a sanitized, hydrogen-suppressed single ligand")
    initial = Chem.Mol(parent)
    diagnostics = {"status": "ineligible", "searched": 0, "accepted": 0, "accepted_before_limit": 0, "rejected": {},
                   "incomplete": False, "truncated": False, "capped": False,
                   "enumerator_status": None, "limit": limit, "max_tautomers": max_tautomers}
    if any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in initial.GetAtoms()):
        diagnostics["reason"] = "isotope_or_radical"
        return RingResult((initial,), diagnostics)
    atoms, rings = _atoms(initial), _ring_labels(initial)
    h = _hydrogens(initial)
    eligible = Counter(rings[i] for i in rings if atoms[i][:3] == (7, 0, True) and h[i] == 0)
    if not any(eligible[rings[i]] for i in rings if atoms[i][:3] == (7, 0, True) and h[i] == 1):
        diagnostics["reason"] = "no_ring_nitrogen_donor_acceptor_pair"
        return RingResult((initial,), diagnostics)
    bonds, stereo = _bonds(initial), _stereo(initial)
    tagged = Chem.Mol(initial)
    identity = "_ring_state_index_" + uuid4().hex
    for i, atom in enumerate(tagged.GetAtoms()):
        atom.SetIntProp(identity, i)
    engine = rdMolStandardize.TautomerEnumerator()
    engine.SetMaxTautomers(max_tautomers)
    engine.SetMaxTransforms(max_tautomers * 8)
    engine.SetRemoveSp3Stereo(False)
    engine.SetRemoveBondStereo(False)
    engine.SetReassignStereo(False)
    candidates = engine.Enumerate(tagged)
    status = str(candidates.status)
    incomplete = candidates.status != rdMolStandardize.TautomerEnumeratorStatus.Completed
    unique, rejected = {}, Counter()
    parent_key = _canonical(initial)
    for proposed in candidates:
        state, reason = _edit(initial, proposed, identity, atoms, bonds, stereo, h, rings)
        if state is None:
            rejected[reason] += 1
            continue
        key = _canonical(state)
        if key == parent_key or key in unique:
            rejected["canonical_duplicate"] += 1
        else:
            unique[key] = state
    kept = sorted(unique)[:limit - 1]
    truncated = len(kept) < len(unique)
    diagnostics.update(status="incomplete" if incomplete else "ok", searched=len(candidates),
                       accepted=len(kept), accepted_before_limit=len(unique), rejected=dict(rejected),
                       incomplete=incomplete, truncated=truncated, capped=incomplete or truncated,
                       enumerator_status=status)
    return RingResult((initial, *(unique[key] for key in kept)), diagnostics)
