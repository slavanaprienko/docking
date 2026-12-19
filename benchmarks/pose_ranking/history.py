"""Rank FDPOSE1 poses with earlier co-crystal ligands in the same pocket frame.

The caller establishes temporal eligibility and aligns each template to the
archive receptor. This module performs no alignment and accepts no query
reference coordinates or activity labels.
"""
from dataclasses import dataclass
from itertools import product
import math
from numbers import Integral

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Lipinski, rdFingerprintGenerator, rdFMCS
from scipy.spatial.distance import cdist


_MAX_TEMPLATES = 6
_MAX_MAPS = 24
_MAX_POSES = 1152 + 96 * 3  # Thorough pool, plus at most three snapshots per guided start.
_MAX_MODES = 24
_WEIGHTS = np.array([.22, 1., 1., 1.5, 1.5, .55, .8, .32, .44, .5, .5], np.float32)
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_ATOM_PAIR = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)


@dataclass(frozen=True)
class HistoryTemplate:
    """An earlier heavy-atom ligand with coordinates in molecule atom order.

    Frozen mappings are sequences of (template atom, query atom) pairs.
    None requests MCS where eligible. An empty sequence replays shape-only
    transfer. Explicit confidence and status are for replaying frozen inputs.
    Use a source ID from the same namespace as query_source_id.
    """

    source_id: str
    molecule: Chem.Mol
    coordinates: np.ndarray
    alignment_rmsd: float
    priority: float | None = None
    mappings: tuple | None = None
    mapping_status: str | None = None
    confidence: float | None = None
    atom_names: tuple[str, ...] | None = None
    mutated: bool = False


@dataclass(frozen=True)
class TemplateDiagnostic:
    source_id: str
    graph_key: str
    status: str
    tanimoto: float | None = None
    atom_pair_dice: float | None = None
    priority: float | None = None
    alignment_rmsd: float | None = None
    mapped_atoms: int = 0
    coverage: float = 0.
    fraction: float = 0.
    confidence: float = 0.
    weight: float = 0.
    mappings: tuple = ()


@dataclass(frozen=True)
class HistoryPlan:
    """Filtered, mapped templates shared by candidate generation and scoring."""

    query: Chem.Mol
    query_features: np.ndarray
    templates: tuple[TemplateDiagnostic, ...]
    rejected: tuple[TemplateDiagnostic, ...]
    coordinates: tuple[np.ndarray, ...]
    features: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class HistoryRanking:
    """Candidate indices in archive order space, plus replay diagnostics.

    scores contains the best-weight template, weighted mean, and per-column
    maximum, each in shape/chemistry/MCS/hybrid order. The native learned pose
    order is returned for both arms when history is unavailable.
    """

    with_history: np.ndarray
    aligned_only: np.ndarray
    scores: np.ndarray
    confidence: float
    templates: tuple[TemplateDiagnostic, ...]
    rejected: tuple[TemplateDiagnostic, ...]
    with_contacts: np.ndarray | None = None


def _heavy_molecule(molecule, name):
    if (not isinstance(molecule, Chem.Mol) or not molecule.GetNumAtoms()
            or any(a.GetAtomicNum() <= 1 or a.HasQuery() for a in molecule.GetAtoms())
            or len(Chem.GetMolFrags(molecule)) != 1):
        raise ValueError(f"{name} must be a connected heavy-atom molecular graph")


def graph_key(molecule):
    """Canonical element-labelled connectivity, ignoring stereo, H and bond order.

    The same heavy connectivity compares equal across protonation, charge,
    aromaticity, tautomer, isotope and stereo variants.
    """
    if not isinstance(molecule, Chem.Mol):
        raise ValueError("Expected an RDKit molecule")
    graph = Chem.RWMol()
    indices = {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() > 1:
            clean = Chem.Atom(atom.GetAtomicNum())
            clean.SetNoImplicit(True)
            indices[atom.GetIdx()] = graph.AddAtom(clean)
    if not indices:
        raise ValueError("Expected at least one heavy atom")
    for bond in molecule.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in indices and b in indices:
            graph.AddBond(indices[a], indices[b], Chem.BondType.SINGLE)
    return Chem.MolToSmiles(graph, canonical=True, isomericSmiles=False)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _source_id(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("Source IDs must be nonempty strings")
    return value.strip().casefold()


def _names(values, count, name):
    if isinstance(values, str):
        raise ValueError(f"{name} atom names must be an ordered sequence")
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} atom names must be an ordered sequence") from error
    if (len(result) != count or any(not isinstance(v, str) or not v or "\0" in v for v in result)
            or len(set(result)) != count):
        raise ValueError(f"{name} requires one unique name per heavy atom")
    return result


def _molecule_names(molecule, names, name):
    known = tuple(a.GetProp("ccd_name") if a.HasProp("ccd_name") else None for a in molecule.GetAtoms())
    if names is None:
        return _names(known, len(known), name)
    result = _names(names, len(known), name)
    if any(k is not None and k != n for k, n in zip(known, result, strict=True)):
        raise ValueError(f"{name} names disagree with the molecule atom order")
    return result


def _array(value, name, dtype):
    try:
        source = np.asarray(value)
        if source.dtype.kind not in "iuf":
            raise ValueError
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.asarray(source, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite numeric array") from error
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite numeric array")
    return result


def _archive_inputs(query, archive, query_atom_names):
    try:
        xyz = _array(archive["poses_A"], "Archive poses", np.float32)
        width = query.GetNumAtoms()
        if xyz.ndim != 3 or xyz.shape[1:] != (width, 3) or len(xyz) > _MAX_POSES:
            raise ValueError("Archive poses do not match the query heavy-atom dimensions")
        known = _molecule_names(query, query_atom_names, "Query")
        if _names(archive["ccd_names"], width, "Archive") != known:
            raise ValueError("Archive atom names disagree with the query atom order")
        arrays = tuple(_array(archive[k], f"Archive {k}", np.float32)
                       for k in ("native_energy", "evidence", "preference"))
        if any(a.shape != (len(xyz),) for a in arrays):
            raise ValueError("Archive energy and ranking vectors must cover all poses")
        ranked = np.asarray(archive["ranked_indices"])
        if (ranked.ndim != 1 or not np.issubdtype(ranked.dtype, np.integer)
                or len(ranked) != min(len(xyz), _MAX_MODES) or np.any(ranked < 0)
                or np.any(ranked >= len(xyz)) or len(np.unique(ranked)) != len(ranked)):
            raise ValueError("Expected the archive's unique in-range native ranked indices")
    except KeyError as error:
        raise ValueError(f"Ranked archive is missing {error.args[0]}") from error
    return xyz, *arrays, ranked


def _template_inputs(template):
    _heavy_molecule(template.molecule, "Template")
    mol = template.molecule
    if template.atom_names is not None:
        _molecule_names(mol, template.atom_names, "Template")
    xyz = _array(template.coordinates, "Template coordinates", np.float64)
    if xyz.shape != (mol.GetNumAtoms(), 3):
        raise ValueError("Template coordinates must have one point per heavy atom in graph order")
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        distance = np.linalg.norm(xyz[a] - xyz[b])
        if not .25 <= distance <= 4.:
            raise ValueError(f"Template coordinates have an implausible bond length at atoms {a}, {b}")
    rmsd = _number(template.alignment_rmsd, "Alignment RMSD")
    if rmsd < 0:
        raise ValueError("Alignment RMSD must be nonnegative")
    return xyz, rmsd


def _fingerprint(molecule):
    return _MORGAN.GetFingerprint(molecule), _ATOM_PAIR.GetCountFingerprint(molecule)


def _chemical(molecule):
    accept = {i[0] for i in Lipinski._HAcceptors(molecule)}
    donor = {i[0] for i in Lipinski._HDonors(molecule)}
    features = []
    for atom in molecule.GetAtoms():
        i = atom.GetIdx()
        number = atom.GetAtomicNum()
        charge = atom.GetFormalCharge()
        features.append([1., i in accept, i in donor, charge > 0, charge < 0, atom.GetIsAromatic(),
                         number in (9, 17, 35, 53), number == 6 and not atom.GetIsAromatic(),
                         number == 16, number == 7, number == 8])
    return np.asarray(features, np.float32)


def _mapping(query, template, query_features, template_features):
    match = rdFMCS.FindMCS([query, template], timeout=1, atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrder, matchValences=False,
                           ringMatchesRingOnly=True, completeRingsOnly=True)
    if match.canceled:
        return (), "timeout"
    if match.numAtoms < 6:
        return (), "small"
    pattern = Chem.MolFromSmarts(match.smartsString)
    if pattern is None:
        return (), "pattern"
    left = query.GetSubstructMatches(pattern, uniquify=False, maxMatches=32)
    right = template.GetSubstructMatches(pattern, uniquify=False, maxMatches=32)
    mappings = set()
    for x, y in product(left, right):
        if any(query.GetAtomWithIdx(i).GetFormalCharge() * template.GetAtomWithIdx(j).GetFormalCharge() < 0
               for i, j in zip(x, y, strict=True)):
            continue
        mappings.add(tuple(sorted(zip(y, x, strict=True))))

    def priority(mapping):
        return (sum(int(np.count_nonzero(query_features[i] != template_features[j])) for j, i in mapping),
                mapping)

    return tuple(sorted(mappings, key=priority)[:_MAX_MAPS]), "ok" if mappings else "unmatched"


def _frozen_mappings(query, template, mappings):
    try:
        mappings = tuple(tuple(tuple(pair) for pair in mapping) for mapping in mappings)
    except TypeError as error:
        raise ValueError("Expected mappings of (template atom, query atom) pairs") from error
    if not mappings:
        return ()
    width = len(mappings[0])
    if len(mappings) > _MAX_MAPS or width < 6:
        raise ValueError("Frozen mappings require six or more matched atoms and at most 24 mappings")
    for mapping in mappings:
        if len(mapping) != width or any(len(pair) != 2 for pair in mapping):
            raise ValueError("Frozen mappings must share one width and contain atom pairs")
        for j, i in mapping:
            if (any(isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) for k in (j, i))
                    or not (0 <= j < template.GetNumAtoms() and 0 <= i < query.GetNumAtoms())):
                raise ValueError("Frozen mapping atom index is outside its molecular graph")
            a, b = template.GetAtomWithIdx(int(j)), query.GetAtomWithIdx(int(i))
            if a.GetAtomicNum() != b.GetAtomicNum() or a.GetFormalCharge() * b.GetFormalCharge() < 0:
                raise ValueError("Frozen mapping pairs incompatible atoms")
        if any(len(set(indices)) != width for indices in zip(*mapping, strict=True)):
            raise ValueError("Frozen mappings must be one-to-one")
        lookup = {int(j): int(i) for j, i in mapping}
        pending = [next(iter(lookup))]
        reached = set(pending)
        while pending:
            j = pending.pop()
            for neighbor in template.GetAtomWithIdx(j).GetNeighbors():
                k = neighbor.GetIdx()
                if (k in lookup and k not in reached
                        and query.GetBondBetweenAtoms(lookup[j], lookup[k]) is not None):
                    reached.add(k)
                    pending.append(k)
        if len(reached) != width:
            raise ValueError("Frozen mapping does not preserve a connected common scaffold")
    return tuple(tuple((int(j), int(i)) for j, i in mapping) for mapping in mappings)


def _template_scores(xyz, query_features, points, template_features, mappings, coverage):
    n, atoms = xyz.shape[:2]
    distance2 = cdist(xyz.reshape(-1, 3), points, "sqeuclidean").reshape(n, atoms, len(points))
    distance2 = distance2.astype(np.float32)
    nearby = np.exp(-distance2 / (2 * 1.10**2))

    def symmetric(matrix):
        return .62 * matrix.max(2).mean(1) + .38 * matrix.max(1).mean(1)

    shape = symmetric(nearby)
    weighted = query_features * _WEIGHTS
    agree = weighted @ template_features.T
    denominator = weighted.sum(1)[:, None] + (template_features * _WEIGHTS).sum(1)[None, :]
    chemical = symmetric(nearby * (2 * agree / denominator))
    mapped = np.zeros(n)
    for mapping in mappings:
        j, i = np.asarray(mapping).T
        score = np.exp(-distance2[:, i, j] / (2 * 1.45**2)).mean(1)
        mapped = np.maximum(mapped, score)
    hybrid = (.48 * shape + .52 * chemical) * (1. - .54 * coverage) + .54 * coverage * mapped
    return np.stack([shape, chemical, np.sqrt(coverage) * mapped, hybrid], axis=1)


def _distances(xyz):
    centered = (xyz - xyz.mean(axis=0)).reshape(len(xyz), -1).astype(np.float32)
    centered /= np.sqrt(np.float32(xyz.shape[1]))
    norm = (centered * centered).sum(axis=1)
    distance2 = np.maximum(norm[:, None] + norm[None, :] - 2 * (centered @ centered.T), 0)
    np.fill_diagonal(distance2, 0.)
    return distance2


def _diverse(distance2, score):
    order = np.argsort(-score, kind="stable")
    available = np.ones(len(score), dtype=bool)
    selected = []
    for i in order:
        if available[i]:
            selected.append(int(i))
            available &= distance2[i] >= 2.**2
            if len(selected) == _MAX_MODES:
                return selected
    return (selected + [int(i) for i in order if i not in selected])[:_MAX_MODES]


def _cover(distance2, score, prior, *, first=None):
    density = np.exp(-.5 * distance2 / (.75 * .75))
    kernel = np.exp(-.5 * distance2 / (2.0 * .66)**2)
    relative = score - score.max()
    posterior = np.exp(np.maximum(-40, 1.25 * relative)) / np.maximum(density.sum(1), 1.)**.55
    preference = np.exp(.28 * relative)
    preference *= np.exp(.30 * (prior - prior.max()))
    available = np.ones(len(score), dtype=bool)
    selected = []
    for _ in range(_MAX_MODES):
        if not available.any():
            break
        if first is not None and not selected:
            if not 0 <= first < len(score):
                raise ValueError("Invalid first pose for history selection")
            i = int(first)
        else:
            gain = (kernel @ posterior) * preference
            i = int(np.argmax(np.where(available, gain, -1.)))
        selected.append(i)
        available[distance2[i] < 1.45**2] = False
        available[i] = False
        posterior *= 1 - kernel[i]
    order = np.argsort(-score, kind="stable")
    return (selected + [int(i) for i in order if i not in selected])[:_MAX_MODES]


def _history_prior(energy, scores, confidence, overlap=None, similarity=None):
    anchors = np.argsort(energy, kind="stable")[:max(20, len(energy) // 5)]

    def zscore(values, floor):
        return (values - values[anchors].mean()) / max(floor, values[anchors].std())

    prior = .65 * (confidence * zscore(scores[:, 6], .055)) + .35 * (confidence * zscore(scores[:, 7], .065))
    if overlap is None:
        return prior, None
    scale = .30 if similarity >= .40 else .65
    return prior, prior + scale * np.clip(zscore(overlap, .15), -2.5, 3.5)


def _history_order(xyz, energy, evidence, preference, scores, confidence, overlap, similarity):
    prior, with_contacts = _history_prior(energy, scores, confidence, overlap, similarity)

    def combine(signal):
        mass = evidence + signal
        vote = preference + 1.3 * signal
        subset = np.unique(np.r_[np.argsort(-vote, kind="stable")[:128], np.argsort(-mass, kind="stable")[:248]])
        return subset[_cover(_distances(xyz[subset]), mass[subset], vote[subset])]

    combined = combine(prior)
    contacts = combine(with_contacts) if with_contacts is not None else None
    order = np.argsort(-prior, kind="stable")[:384]
    only = order[_diverse(_distances(xyz[order]), prior[order])]
    return combined, only, contacts


def plan_history(query, templates, *, query_source_id, pocket_center=None, preserve_template_order=False):
    """Select and map up to six distinct earlier ligands before docking.

    By default templates are ordered by descending priority and then source ID.
    In the absence of explicit priority, use .67 Morgan Tanimoto + .33 atom-pair
    Dice, minus .025 per angstrom alignment RMSD, .01 for a mutated template,
    and .007 per angstrom of template-center offset if pocket_center is given.
    Set preserve_template_order for frozen replays. MCS is tried for the first
    four templates with Morgan Tanimoto >= .12, unless mappings are supplied.
    Timeout, small/unmatched MCS and explicit empty mappings use shape and
    chemical features. Identical connectivity and source overlaps are
    reported as rejections.
    """
    _heavy_molecule(query, "Query")
    query_id = _source_id(query_source_id)
    query_key = graph_key(query)
    query_fp = _fingerprint(query)
    query_features = _chemical(query)
    center = None if pocket_center is None else _array(pocket_center, "Pocket center", np.float64)
    if center is not None and center.shape != (3,):
        raise ValueError("Pocket center must contain three coordinates")
    records = []
    rejected = []
    for template in templates:
        if not isinstance(template, HistoryTemplate):
            raise ValueError("Expected HistoryTemplate instances")
        source = _source_id(template.source_id)
        points, rmsd = _template_inputs(template)
        key = graph_key(template.molecule)
        reason = ("identical_query_graph" if key == query_key else
                  "query_source" if source == query_id else None)
        if reason:
            rejected.append(TemplateDiagnostic(template.source_id, key, reason))
            continue
        fp = _fingerprint(template.molecule)
        similarity = float(DataStructs.TanimotoSimilarity(query_fp[0], fp[0]))
        dice = float(DataStructs.DiceSimilarity(query_fp[1], fp[1]))
        offset = 0. if center is None else np.linalg.norm(points.mean(axis=0) - center)
        priority = (.67 * similarity + .33 * dice - .025 * rmsd - .007 * offset - .01 * bool(template.mutated)
                    if template.priority is None else _number(template.priority, "Template priority"))
        records.append((source, key, template, points, rmsd, similarity, dice, priority))
    if not preserve_template_order:
        records.sort(key=lambda row: (-row[7], row[0]))

    seen_sources, seen_graphs = set(), set()
    selected = []
    for source, key, template, points, rmsd, similarity, dice, priority in records:
        reason = ("duplicate_source" if source in seen_sources else
                  "duplicate_template_graph" if key in seen_graphs else
                  "template_limit" if len(selected) == _MAX_TEMPLATES else None)
        if reason:
            rejected.append(TemplateDiagnostic(template.source_id, key, reason))
            continue
        seen_sources.add(source)
        seen_graphs.add(key)
        template_features = _chemical(template.molecule)
        if template.mappings is not None:
            mappings = _frozen_mappings(query, template.molecule, template.mappings)
            status = template.mapping_status or ("ok" if mappings else "no_map")
            if status not in ("ok", "timeout", "small", "pattern", "unmatched", "no_map") or (status == "ok") != bool(mappings):
                raise ValueError("Frozen mapping status conflicts with its atom pairs")
        elif template.mapping_status is not None:
            raise ValueError("Frozen mapping status requires supplied mappings")
        elif len(selected) < 4 and similarity >= .12:
            mappings, status = _mapping(query, template.molecule, query_features, template_features)
        else:
            mappings, status = (), "no_map"
        mapped = len(mappings[0]) if mappings else 0
        coverage = mapped / query.GetNumAtoms()
        fraction = mapped / max(query.GetNumAtoms(), template.molecule.GetNumAtoms())
        confidence = (float(np.clip(.10 + 1.12 * similarity + .47 * coverage - .03 * rmsd, .10, 1.))
                      if template.confidence is None else _number(template.confidence, "Template confidence"))
        if not 0 <= confidence <= 1:
            raise ValueError("Template confidence must be in [0, 1]")
        selected.append((template.source_id, key, status, similarity, dice, priority, rmsd,
                         mapped, coverage, fraction, confidence, mappings, points, template_features))

    if not selected:
        return HistoryPlan(query, query_features, (), tuple(rejected), (), ())
    weight = np.asarray([5. * row[5] + 2. * row[8] - .28 * i for i, row in enumerate(selected)])
    if not np.isfinite(weight).all():
        raise ValueError("Template priorities are outside the supported range")
    weight = np.exp(weight - weight.max())
    weight /= weight.sum()
    diagnostics = tuple(TemplateDiagnostic(*row[:11], float(w), row[11])
                        for row, w in zip(selected, weight, strict=True))
    return HistoryPlan(query, query_features, diagnostics, tuple(rejected),
                       tuple(row[-2] for row in selected), tuple(row[-1] for row in selected))


def guide_mappings(plan, *, query_atom_names=None):
    """Allocate up to 96 starts across two previous ligands and four maps each."""
    names = _molecule_names(plan.query, query_atom_names, "Query")
    eligible = [i for i, record in enumerate(plan.templates)
                if record.mapped_atoms >= 6 and record.coverage >= .20 and record.fraction >= .12]

    def priority(i):
        record = plan.templates[i]
        return -.55 * record.coverage - .45 * record.priority

    selected = sorted(eligible, key=priority)[:2]
    result = []
    for i in selected:
        choices = plan.templates[i].mappings[:4]
        count, remainder = divmod(96 // len(selected), len(choices))
        for j, mapping in enumerate(choices):
            targets = [(names[q], tuple(plan.coordinates[i][t])) for t, q in mapping]
            result.append((count + (j < remainder), targets))
    return result


def rank_prepared(plan, archive, *, query_atom_names=None, contact_overlap=None):
    """Rank the original or augmented archive with one precomputed template plan.

    When supplied, contact_overlap is the directional residue similarity for
    every candidate. A separate order retains the history-only comparison.
    """
    xyz, energy, evidence, preference, ranked = _archive_inputs(plan.query, archive, query_atom_names)
    if contact_overlap is not None:
        contact_overlap = _array(contact_overlap, "Contact overlap", np.float32)
        if contact_overlap.shape != (len(xyz),):
            raise ValueError("Contact overlap must cover every pose")
    if not plan.templates or not len(xyz):
        return HistoryRanking(ranked.copy(), ranked.copy(), np.zeros((len(xyz), 12), np.float32),
                              0., plan.templates, plan.rejected)
    weight = np.asarray([row.weight for row in plan.templates])
    best = int(np.argmax(weight))
    largest_pair = max(plan.query.GetNumAtoms() * len(points) for points in plan.coordinates)
    block = min(192, max(1, 2_000_000 // largest_pair))
    sections = []
    for start in range(0, len(xyz), block):
        poses = xyz[start:start + block]
        score = np.stack([_template_scores(poses, plan.query_features, points, feat, row.mappings, row.coverage)
                          for row, points, feat in zip(plan.templates, plan.coordinates, plan.features, strict=True)])
        sections.append(np.column_stack((score[best], (score * weight[:, None, None]).sum(0), score.max(0))))
    scores = np.concatenate(sections).astype(np.float16).astype(np.float32)
    confidence = plan.templates[best].confidence
    if confidence:
        combined, aligned, contacts = _history_order(xyz, energy, evidence, preference, scores,
                                                     confidence, contact_overlap, plan.templates[0].tanimoto)
    else:
        combined, aligned, contacts = ranked.copy(), ranked.copy(), None
    return HistoryRanking(combined, aligned, scores, confidence, plan.templates, plan.rejected, contacts)


def rank_history(query, archive, templates, *, query_source_id, query_atom_names=None,
                 pocket_center=None, preserve_template_order=False):
    """Score an FDPOSE1 archive. No usable history returns the native learned order."""
    plan = plan_history(query, templates, query_source_id=query_source_id, pocket_center=pocket_center,
                        preserve_template_order=preserve_template_order)
    return rank_prepared(plan, archive, query_atom_names=query_atom_names)
