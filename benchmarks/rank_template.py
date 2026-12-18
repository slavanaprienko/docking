#!/usr/bin/env python3
"""Rerank refined Fixed Dock poses with aligned, scaffold-excluded co-crystals."""

import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import gemmi
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from prepare_placement_guide import align, bound_coordinates, cif_value, component, protein_trace, select_alternative
from run import ATOM_FIELDS, read_ccd, rows


SCHEMA = 1
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def chemistry_keys(graph):
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=graph)
    fingerprint = GENERATOR.GetFingerprint(graph)
    return scaffold, fingerprint


def query_component(path):
    # The docker identifies a query by its data block name. Locally generated
    # CCDs have that name and atom/bond rows without the deposition metadata.
    code = gemmi.cif.read_file(str(path)).sole_block().name
    molecule, atoms = read_ccd(path)
    if not code or not atoms or len(atoms) != molecule.GetNumAtoms():
        raise ValueError(f'{path.name} must contain a named CCD with unique atom names')
    if not np.isfinite(molecule.GetConformer().GetPositions()).all():
        raise ValueError(f'{path.name} has nonfinite CCD ideal coordinates')
    settings = Chem.RemoveHsParameters()
    settings.removeIsotopes = True
    settings.removeDefiningBondStereo = True
    graph = Chem.RemoveHs(molecule, settings)
    if len(Chem.GetMolFrags(graph)) != 1 or any(atom.GetAtomicNum() <= 1 for atom in graph.GetAtoms()):
        raise ValueError(f'{path.name} must provide a connected heavy-atom graph')
    connectivity = Chem.MolToInchiKey(graph)[:14]
    if not connectivity:
        raise ValueError(f'{path.name} has no verified CCD connectivity')
    return code, graph, connectivity


def receptor_atoms(block, chain, model):
    residues = defaultdict(list)
    for row in block.find('_atom_site.', ATOM_FIELDS):
        if row.str(0) not in ('ATOM', 'HETATM') or row.str(1).upper() in ('H', 'D'):
            continue
        if row.str(4) != chain or row.str(12) != model:
            continue
        record = [gemmi.cif.as_string(value) for value in row]
        residues[record[6], record[15]].append(record)
    selected = [row for group in residues.values() for row in select_alternative(group)]
    points = np.array([tuple(map(float, row[8:11])) for row in selected], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f'chain {chain!r} lacks finite first-model protein atoms')
    return points


def structure(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    entry = cif_value(block, '_entry.id').upper()
    if not entry:
        raise ValueError(f'{path} has no deposited entry ID')
    return block, entry


def prepare(receptor, chain, center, manifest, radius):
    receiver, entry = structure(receptor)
    accession, _, _, sequence, coordinates = protein_trace(receiver, chain)
    records = json.loads(manifest.read_text())['templates']
    if not isinstance(records, list) or not records:
        raise ValueError('template manifest must list at least one donor')
    proposed = []
    rejected = []
    seen = {entry}
    for record in records:
        source = manifest.parent / record['structure']
        ccd = manifest.parent / record['component']
        protein_chain, ligand_chain = record['protein_chain'], record['ligand_chain']
        donor, donor_entry = structure(source)
        if donor_entry in seen:
            raise ValueError(f'donor {donor_entry} repeats the receiver or another donor')
        seen.add(donor_entry)
        target, author, model, donor_seq, donor_trace = protein_trace(donor, protein_chain)
        if target != accession:
            raise ValueError(f'donor {donor_entry} has accession {target}, expected {accession}')
        try:
            rotation, offset, pairs, rmsd = align((sequence, coordinates), (donor_seq, donor_trace))
        except ValueError as error:
            rejected.append(dict(entry=donor_entry, reason=str(error)))
            continue
        code, graph, connectivity = component(ccd)
        ligand = bound_coordinates(donor, ligand_chain, code, author, model, graph)
        protein = receptor_atoms(donor, protein_chain, model)
        contact = cdist(ligand, protein, 'sqeuclidean').min(axis=1) <= 4.5 ** 2
        if not contact.any():
            raise ValueError(f'donor {donor_entry} has no ligand atoms within 4.5 Å of the protein')
        points = ligand[contact] @ rotation + offset
        distance = float(np.linalg.norm(points.mean(axis=0) - center))
        if distance > radius:
            rejected.append(dict(entry=donor_entry, reason='aligned contact centroid outside pocket radius',
                                 distance_A=distance))
            continue
        scaffold, fingerprint = chemistry_keys(graph)
        proposed.append(dict(entry=donor_entry, component=code, connectivity=connectivity,
                             scaffold=scaffold, fingerprint=DataStructs.BitVectToBinaryText(fingerprint).hex(),
                             points=points.tolist(), matched_ca=pairs, alignment_rmsd_A=rmsd,
                             structure_sha256=digest(source), component_sha256=digest(ccd)))
    proposed.sort(key=lambda donor: donor['entry'])
    if not proposed:
        raise ValueError(f'no donor passed the alignment and pocket checks: {rejected}')
    return dict(schema=SCHEMA, receptor=entry, accession=accession, receptor_chain=chain,
                receptor_sha256=digest(receptor), center=list(center), radius_A=radius,
                donors=proposed, rejected=rejected)


@dataclass(frozen=True)
class Donor:
    entry: str
    connectivity: str
    scaffold: str
    fingerprint: object
    points: np.ndarray


def load_donors(path):
    record = json.loads(path.read_text())
    if record['schema'] != SCHEMA or not record['donors']:
        raise ValueError('unsupported or empty template bundle')
    donors = []
    known = {record['receptor']}
    for row in record['donors']:
        points = np.asarray(row['points'], dtype=float)
        fingerprint = bytes.fromhex(row['fingerprint'])
        if (row['entry'] in known or points.ndim != 2 or points.shape[1] != 3
                or not len(points) or not np.isfinite(points).all() or len(fingerprint) != 256):
            raise ValueError(f'invalid prepared donor {row["entry"]}')
        known.add(row['entry'])
        donors.append(Donor(row['entry'], row['connectivity'], row['scaffold'],
                            DataStructs.CreateFromBinaryText(fingerprint), points))
    return record['receptor'], tuple(donors)


@dataclass(frozen=True)
class Pool:
    ids: np.ndarray
    native: np.ndarray
    packing: np.ndarray
    coordinates: np.ndarray


def pose_pool(path, code, graph):
    block = gemmi.cif.read_file(str(path)).sole_block()
    scores = list(rows(block, '_fixed_dock_pose.', ('model_id', 'score', 'packing_score')))
    if not scores:
        raise ValueError('expected pose scores and signed packing from Fixed Dock candidate export')
    ids = np.array([int(row[0]) for row in scores])
    energy = np.array([row[1:] for row in scores], dtype=np.float32).astype(float)
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)) or not np.isfinite(energy).all():
        raise ValueError('expected consecutive model IDs with finite native and packing scores')
    if (energy[:, 1] > 0).any():
        raise ValueError('generic packing scores must be signed attraction values at or below zero')

    atoms = {atom.GetProp('ccd_name'): (i, atom.GetSymbol().upper()) for i, atom in enumerate(graph.GetAtoms())}
    coordinates = np.full((len(ids), len(atoms), 3), np.nan, dtype=np.float32)
    fields = ('pdbx_PDB_model_num', 'label_comp_id', 'label_atom_id', 'type_symbol', 'Cartn_x', 'Cartn_y', 'Cartn_z')
    for mode, compound, name, element, *xyz in rows(block, '_atom_site.', fields):
        index = int(mode) - 1
        if not (0 <= index < len(ids)) or compound != code:
            raise ValueError('pose model or CCD component does not match candidate scores')
        if element.upper() in ('H', 'D'):
            continue
        atom = atoms.get(name)
        if atom is None or element.upper() != atom[1] or not np.isnan(coordinates[index, atom[0], 0]):
            raise ValueError(f'unexpected or repeated model atom {name!r}')
        point = np.array(xyz, dtype=np.float32)
        if not np.isfinite(point).all():
            raise ValueError(f'nonfinite coordinate for model atom {name!r}')
        coordinates[index, atom[0]] = point
    if not np.isfinite(coordinates).all():
        raise ValueError('candidate export lacks a complete heavy-atom set for each pose')
    return Pool(ids, energy[:, 0], energy[:, 1], coordinates.astype(float))


class Matcher:
    def __init__(self, library):
        self.kernel = None
        if library:
            self.kernel = ctypes.CDLL(str(Path(library).resolve())).match
            self.kernel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            self.kernel.restype = ctypes.c_int

    def match(self, matrices):
        batches, n, m = matrices.shape
        if self.kernel is None or max(n, m) > 128:
            return np.array([matrix[linear_sum_assignment(matrix, maximize=True)].sum() for matrix in matrices])
        slots = np.empty((batches, min(n, m)), np.int32)
        initial = np.empty(batches, np.int32)
        status = self.kernel(matrices.ctypes.data, batches, n, m, slots.ctypes.data, initial.ctypes.data, None)
        if status:
            raise RuntimeError(f'template assignment kernel failed with status {status}')
        return matrices.reshape(batches, -1)[np.arange(batches)[:, None], slots].sum(axis=1)

    def shape(self, poses, points):
        n, m = poses.shape[1], len(points)
        batch_size = max(1, (4 * 1024 * 1024) // (8 * n * m))
        totals = np.empty(len(poses))
        for first in range(0, len(poses), batch_size):
            block = poses[first:first + batch_size]
            weights = cdist(block.reshape(-1, 3), points, 'sqeuclidean')
            weights *= -0.5
            np.exp(weights, out=weights)
            totals[first:first + len(block)] = self.match(weights.reshape(len(block), n, m))
        return totals


def normalize(values):
    lo, hi = np.quantile(values, (0.25, 0.75))
    return values / max(1.0, hi - lo)


def template_scores(pool, points, matcher):
    shape = np.zeros(len(pool.ids))
    for donor in points:
        shape += matcher.shape(pool.coordinates, donor) / len(points)
    combined = normalize(pool.native - 0.5 * pool.packing) - normalize(shape)
    return combined, shape


def choose(scores, coordinates, limit):
    order = np.argsort(scores, kind='stable')
    eligible = np.ones(len(order), dtype=bool)
    selected = []
    for index in order:
        if not eligible[index]:
            continue
        selected.append(int(index))
        if len(selected) == limit:
            break
        eligible &= np.square(coordinates - coordinates[index]).sum(axis=(1, 2)) >= 2.25 * coordinates.shape[1]
    return order.tolist(), selected


def rank(receiver, donors, ligand, poses, matcher, limit):
    code, graph, connectivity = query_component(ligand)
    pool = pose_pool(poses, code, graph)
    return rank_pool(receiver, donors, code, graph, connectivity, pool, matcher, limit)


def rank_pool(receiver, donors, code, graph, connectivity, pool, matcher, limit):
    scaffold, fingerprint = chemistry_keys(graph)
    eligible = []
    excluded = []
    for donor in donors:
        similarity = DataStructs.TanimotoSimilarity(fingerprint, donor.fingerprint)
        reason = None
        if connectivity == donor.connectivity:
            reason = 'connectivity'
        elif scaffold == donor.scaffold:
            reason = 'scaffold'
        elif similarity >= 0.65:
            reason = 'similarity'
        if reason:
            excluded.append(dict(entry=donor.entry, reason=reason, tanimoto=similarity))
        else:
            eligible.append(donor)
    if eligible:
        scores, shape = template_scores(pool, [donor.points for donor in eligible], matcher)
    else:
        scores, shape = pool.native, None
    order, selected = choose(scores, pool.coordinates, limit)
    return dict(method='template_shape' if eligible else 'native', receptor=receiver, component=code,
                donors=[donor.entry for donor in eligible], excluded=excluded,
                model_id=int(pool.ids[selected[0]]), order=pool.ids[selected].tolist(),
                poses=[dict(model_id=int(pool.ids[i]), score=float(scores[i]), native_score=float(pool.native[i]),
                            packing_score=float(pool.packing[i]), shape_score=float(shape[i]) if shape is not None else None)
                       for i in order])


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('limit must be positive')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='align and prepare other co-crystal structures once')
    prep.add_argument('--receptor', required=True, type=Path)
    prep.add_argument('--chain', required=True, help='receiver protein label_asym_id')
    prep.add_argument('--center', nargs=3, type=float, required=True)
    prep.add_argument('--radius', type=float, default=8, help='maximum aligned donor contact centroid distance in Å')
    prep.add_argument('--templates', required=True, type=Path, help='JSON donor manifest')
    prep.add_argument('--out', required=True, type=Path)
    single = commands.add_parser('rank', help='rank one full candidate CIF from the prepared receptor')
    single.add_argument('--ligand', required=True, type=Path)
    single.add_argument('--poses', required=True, type=Path)
    stream = commands.add_parser('stream', help='rank one candidate pool per input JSON line')
    for command in (single, stream):
        command.add_argument('--prepared', required=True, type=Path)
        command.add_argument('--limit', type=positive, default=9)
        command.add_argument('--matcher', default=os.environ.get('FIXED_DOCK_TEMPLATE_MATCHER'),
                             help='optional native matcher shared library')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            if not np.isfinite([*args.center, args.radius]).all() or args.radius <= 0:
                raise ValueError('center must be finite and pocket radius must be positive and finite')
            bundle = prepare(args.receptor, args.chain, np.array(args.center), args.templates, args.radius)
            with args.out.open('x', encoding='utf-8') as destination:
                json.dump(bundle, destination, indent=2, allow_nan=False)
                destination.write('\n')
            return
        receiver, donors = load_donors(args.prepared)
        matcher = Matcher(args.matcher)
        if args.command == 'rank':
            print(json.dumps(rank(receiver, donors, args.ligand, args.poses, matcher, args.limit), allow_nan=False))
            return
        for line in sys.stdin:
            request_id = None
            try:
                request = json.loads(line)
                request_id = request['id']
                result = rank(receiver, donors, Path(request['ligand']), Path(request['poses']), matcher, args.limit)
                response = dict(id=request_id, result=result)
            except (KeyError, ValueError, RuntimeError, OSError, TypeError) as error:
                response = dict(id=request_id, error=str(error))
            print(json.dumps(response, separators=(',', ':'), allow_nan=False), flush=True)
    except (KeyError, ValueError, RuntimeError, OSError, TypeError) as error:
        parser.exit(1, f'fixed-dock-rank-template: {error}\n')


if __name__ == '__main__':
    main()
