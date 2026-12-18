#!/usr/bin/env python3
"""Write an offline FDGUIDE1 seed from an independent CCD and a related crystal ligand."""

from argparse import ArgumentParser
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import gemmi
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from posebusters_panel import accessions, taxa
from run import ATOM_FIELDS, alternate_sites, read_ccd, rows


def cif_value(block, field):
    return gemmi.cif.as_string(block.find_value(field) or '?')


def select_alternative(records):
    if any(not np.isfinite(float(row[11])) for row in records):
        raise ValueError('atom site contains non-finite occupancy')
    return alternate_sites(records)


def protein_trace(block, chain):
    """Read only model-one protein Cα geometry, in deposited residue order."""
    entities = dict(rows(block, '_struct_asym.', ('id', 'entity_id')))
    polymers = dict(rows(block, '_entity_poly.', ('entity_id', 'type')))
    entity = entities.get(chain)
    accession = accessions(block).get(entity, set())
    if (not polymers.get(entity, '').startswith('polypeptide(')
            or len(accession) != 1 or taxa(block).get(entity) != {'9606'}):
        raise ValueError(f'chain {chain!r} must identify a protein with one human UniProt accession')
    model = next(rows(block, '_atom_site.', ('pdbx_PDB_model_num',)), ('',))[0]
    residues = defaultdict(list)
    authors = set()
    for row in block.find('_atom_site.', ATOM_FIELDS):
        if row.str(0) != 'ATOM' or row.str(2) != 'CA' or row.str(12) != model:
            continue
        if row.str(4) == chain and row.str(5) == entity:
            values = [gemmi.cif.as_string(token) for token in row]
            authors.add(values[13])
            residues[values[6], values[15]].append(values)
    if not model or len(authors) != 1 or '' in authors or not residues:
        raise ValueError(f'chain {chain!r} lacks an unambiguous first-model protein Cα trace')
    chosen = [row for versions in residues.values() for row in select_alternative(versions)]
    sequence = [row[3] for row in chosen]
    points = np.array([list(map(float, row[8:11])) for row in chosen])
    if not np.isfinite(points).all():
        raise ValueError(f'chain {chain!r} contains non-finite Cα coordinates')
    return next(iter(accession)), next(iter(authors)), model, sequence, points


def align(query, template):
    """Apply the external validation's protein-only sequence matching and proper fit."""
    qseq, qpoints = query
    tseq, tpoints = template
    blocks = SequenceMatcher(None, qseq, tseq, autojunk=False).get_matching_blocks()
    indices = [(block.a + index, block.b + index) for block in blocks for index in range(block.size)]
    count = len(indices)
    if count < 80 or count / max(len(qseq), len(tseq)) < 0.80:
        raise ValueError('protein alignment requires 80 matching Cα atoms and 80% coverage of both traces')
    qidx, tidx = zip(*indices)
    source, target = tpoints[list(tidx)], qpoints[list(qidx)]
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    adjust = np.eye(3)
    adjust[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ adjust @ vt
    translation = b - a @ rotation
    rmsd = float(np.sqrt(np.mean(np.sum((source @ rotation + translation - target)**2, axis=1))))
    if not np.isfinite(rmsd) or rmsd > 1.5:
        raise ValueError(f'protein alignment RMSD {rmsd:.3f} Å exceeds 1.5 Å')
    return rotation, translation, count, rmsd


def component(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    code = cif_value(block, '_chem_comp.id')
    atoms = list(rows(block, '_chem_comp_atom.', ('comp_id', 'atom_id', 'charge')))
    names = [name for _, name, _ in atoms]
    if (not code or not names or any(comp != code or not charge for comp, _, charge in atoms)
            or len(set(names)) != len(names)
            or any(not atom or any(character.isspace() for character in atom) for atom in names)):
        raise ValueError(f'{path.name} must provide one CCD with unique nonempty atom names and formal charges')
    molecule, _ = read_ccd(path)
    if not np.isfinite(molecule.GetConformer().GetPositions()).all():
        raise ValueError(f'{path.name} contains non-finite CCD ideal coordinates')
    settings = Chem.RemoveHsParameters()
    settings.removeIsotopes = True
    settings.removeDefiningBondStereo = True
    graph = Chem.RemoveHs(molecule, settings)
    if len(Chem.GetMolFrags(graph)) != 1 or any(atom.GetAtomicNum() <= 1 for atom in graph.GetAtoms()):
        raise ValueError(f'{path.name} must provide a connected heavy-atom graph')
    key = Chem.MolToInchiKey(graph)[:14]
    if not key:
        raise ValueError(f'{path.name} has no verified CCD connectivity')
    return code, graph, key


def related_maps(query, template):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    similarity = DataStructs.TanimotoSimilarity(generator.GetFingerprint(query), generator.GetFingerprint(template))
    if similarity < 0.25:
        raise ValueError('CCD Morgan similarity is below 0.25')
    match = rdFMCS.FindMCS([query, template], timeout=2, atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrderExact, matchValences=True,
                           ringMatchesRingOnly=True, completeRingsOnly=True)
    if match.canceled:
        raise ValueError('CCD maximum common substructure timed out')
    if match.numAtoms < 8 or match.numAtoms / max(query.GetNumAtoms(), template.GetNumAtoms()) < 0.5:
        raise ValueError('CCD maximum common substructure needs 8 heavy atoms and half of each ligand')
    pattern = Chem.MolFromSmarts(match.smartsString)
    maps = set()
    query_matches = query.GetSubstructMatches(pattern, uniquify=False, maxMatches=32)
    template_matches = template.GetSubstructMatches(pattern, uniquify=False, maxMatches=32)
    for query_match, template_match in product(query_matches, template_matches):
        mapping = tuple(zip(query_match, template_match))
        if all(query.GetAtomWithIdx(q).GetFormalCharge() == template.GetAtomWithIdx(t).GetFormalCharge()
               for q, t in mapping):
            maps.add(tuple(sorted(mapping)))
    if not maps:
        raise ValueError('CCD maximum common substructure has no charge-compatible correspondence')
    maps = sorted(maps)[:16]
    # A guide has one coordinate block, so only maps sharing its template atom set fit it.
    indices = sorted(t for _, t in maps[0])
    names = []
    for mapping in maps:
        by_template = {t: q for q, t in mapping}
        if sorted(by_template) == indices:
            names.append([query.GetAtomWithIdx(by_template[index]).GetProp('ccd_name') for index in indices])
    return indices, names, similarity


def bound_coordinates(block, label, code, author, model, graph):
    entity = dict(rows(block, '_struct_asym.', ('id', 'entity_id'))).get(label)
    if dict(rows(block, '_entity.', ('id', 'type'))).get(entity) != 'non-polymer':
        raise ValueError(f'template ligand label {label!r} must identify a non-polymer entity')
    connected = ('conn_type_id', 'ptnr1_label_asym_id', 'ptnr1_label_comp_id',
                 'ptnr2_label_asym_id', 'ptnr2_label_comp_id')
    for kind, p1, c1, p2, c2 in rows(block, '_struct_conn.', connected):
        if kind.startswith('covale') and (label, code) in ((p1, c1), (p2, c2)):
            raise ValueError('template ligand instance has a deposited covalent connection')
    instances = defaultdict(list)
    for row in block.find('_atom_site.', ATOM_FIELDS):
        if (row.str(0) == 'HETATM' and row.str(1).upper() not in {'H', 'D'}
                and row.str(4) == label and row.str(5) == entity and row.str(12) == model):
            record = [gemmi.cif.as_string(token) for token in row]
            instances[record[3], record[13], record[14], record[15]].append(record)
    if len(instances) != 1:
        raise ValueError(f'template ligand label {label!r} must identify one first-model non-polymer instance')
    (observed, observed_author, _, _), records = next(iter(instances.items()))
    if observed != code or observed_author != author:
        raise ValueError('template ligand instance must agree with the supplied CCD and protein author chain')
    unique = {(row[2], row[7]) for row in records}
    if len(unique) != len(records):
        raise ValueError('template ligand instance contains duplicate atom sites for one alternative')
    expected = {atom.GetProp('ccd_name'): atom.GetSymbol().upper() for atom in graph.GetAtoms()}
    chosen = {row[2]: row for row in select_alternative(records)}
    if {name: row[1].upper() for name, row in chosen.items()} != expected:
        raise ValueError('template ligand instance must match the complete CCD heavy-atom name and element set')
    coordinates = np.array([list(map(float, chosen[name][8:11])) for name in expected])
    if not np.isfinite(coordinates).all():
        raise ValueError('template ligand instance contains non-finite coordinates')
    return coordinates


def prepare(args):
    files = {name: getattr(args, name) for name in
             ('query_receptor', 'query_ccd', 'template_receptor', 'template_ccd')}
    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    query = gemmi.cif.read_file(str(args.query_receptor)).sole_block()
    template = gemmi.cif.read_file(str(args.template_receptor)).sole_block()
    query_entry = cif_value(query, '_entry.id')
    template_entry = cif_value(template, '_entry.id')
    if not query_entry or not template_entry:
        raise ValueError('receptor mmCIFs must preserve their entry identifiers')
    qtarget, _, _, qseq, qpoints = protein_trace(query, args.query_chain)
    ttarget, tauthor, tmodel, tseq, tpoints = protein_trace(template, args.template_chain)
    if qtarget != ttarget:
        raise ValueError(f'query and template chains must share the same human UniProt accession ({qtarget}, {ttarget})')
    rotation, translation, matched, rmsd = align((qseq, qpoints), (tseq, tpoints))
    qcode, qgraph, qkey = component(args.query_ccd)
    tcode, tgraph, tkey = component(args.template_ccd)
    if qcode == tcode or qkey == tkey:
        raise ValueError('query and template CCDs must describe different ligand connectivity')
    indices, names, similarity = related_maps(qgraph, tgraph)
    full_ligand = bound_coordinates(template, args.template_ligand, tcode, tauthor, tmodel, tgraph)
    full_ligand = full_ligand @ rotation + translation
    center = full_ligand.mean(axis=0)
    lines = [f'FDGUIDE1 {len(indices)} {len(names)}']
    lines.extend(' '.join(map(str, point)) for point in full_ligand[indices])
    lines.extend(' '.join(mapping) for mapping in names)
    guide = ('\n'.join(lines) + '\n').encode('ascii')
    audit = {'format': 'FDGUIDE1', 'target': qtarget, 'query_entry': query_entry,
             'query_chain': args.query_chain, 'query_ccd': qcode, 'template_entry': template_entry,
             'template_chain': args.template_chain, 'template_ligand': args.template_ligand,
             'template_ccd': tcode, 'matched_CA': matched, 'receptor_rmsd_A': rmsd, 'morgan': similarity,
             'template_heavy_atoms': tgraph.GetNumAtoms(), 'query_heavy_atoms': qgraph.GetNumAtoms(),
             'matched_heavy_atoms': len(indices), 'maps': len(names), 'center': center.tolist(),
             'inputs_sha256': digests, 'guide_sha256': hashlib.sha256(guide).hexdigest()}
    return guide, audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--query-receptor', type=Path, required=True, help='query receptor mmCIF with PDB metadata')
    parser.add_argument('--query-chain', required=True, help='query receptor label_asym_id')
    parser.add_argument('--query-ccd', type=Path, required=True, help='independent query CCD with ideal coordinates')
    parser.add_argument('--template-receptor', type=Path, required=True, help='template co-crystal deposit mmCIF')
    parser.add_argument('--template-chain', required=True, help='template receptor label_asym_id')
    parser.add_argument('--template-ligand', required=True, help='template ligand label_asym_id in the co-crystal')
    parser.add_argument('--template-ccd', type=Path, required=True, help='template CCD with ideal coordinates')
    parser.add_argument('--out', type=Path, required=True, help='new guide path, with audit JSON printed to stdout')
    args = parser.parse_args()
    try:
        guide, audit = prepare(args)
        with args.out.open('xb') as stream:
            stream.write(guide)
    except (OSError, RuntimeError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(audit, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
