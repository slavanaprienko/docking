#!/usr/bin/env python3
"""Prepare a reusable protein-only docking site from a deposited mmCIF."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import perf_counter

import gemmi


ASSEMBLY = '_pdbx_struct_assembly_gen.'
OPERATORS = '_pdbx_struct_oper_list.'
ATOM_SITE = '_atom_site.'
XYZ = ('Cartn_x', 'Cartn_y', 'Cartn_z')
IDENTITY = gemmi.Transform()
ROOT = Path(__file__).resolve().parent.parent
LOCAL_PRANK = ROOT / 'build-receptor-only/tools/p2rank_2.5.1/prank'


def operation_ids(expression):
    expression = re.sub(r'\s+', '', expression)
    if re.fullmatch(r'(\([^()]+\))+', expression):
        groups = re.findall(r'\(([^()]+)\)', expression)
    elif re.fullmatch(r'[^()]+', expression):
        groups = [expression]
    else:
        raise ValueError(f'invalid assembly operation expression {expression!r}')
    options = []
    for group in groups:
        ids = []
        for token in group.split(','):
            bounds = re.fullmatch(r'(\d+)-(\d+)', token)
            if bounds:
                start, stop = map(int, bounds.groups())
                if stop < start:
                    raise ValueError(f'reversed assembly operation range {token!r}')
                ids.extend(map(str, range(start, stop + 1)))
            elif token:
                ids.append(token)
            else:
                raise ValueError(f'empty assembly operation in {expression!r}')
        options.append(ids)
    return product(*options)


def operators(block):
    matrix = [f'matrix[{i}][{j}]' for i in (1, 2, 3) for j in (1, 2, 3)]
    vector = [f'vector[{i}]' for i in (1, 2, 3)]
    transforms = {}
    for row in block.find(OPERATORS, ['id', *matrix, *vector]):
        name = row.str(0)
        values = [gemmi.cif.as_number(token) for token in list(row)[1:]]
        if name in transforms or not all(map(math.isfinite, values)):
            raise ValueError(f'invalid assembly operation {name!r}')
        transform = gemmi.Transform()
        transform.mat.fromlist([values[:3], values[3:6], values[6:9]])
        transform.vec.fromlist(values[9:])
        transforms[name] = transform
    return transforms


def assembly_images(block, protein_chains, chain, assembly_id):
    generators = [(row.str(0), row.str(1), row.str(2).split(','))
                  for row in block.find(ASSEMBLY, ['assembly_id', 'oper_expression', 'asym_id_list'])]
    available = [name for name, _, chains in generators if chain in chains]
    if assembly_id is None and not available:
        return None, {chain: [IDENTITY]}
    assembly_id = assembly_id or available[0]
    if assembly_id not in available:
        raise ValueError(f'assembly {assembly_id!r} does not include protein label chain {chain!r}')
    transforms = operators(block)
    images = {}
    for name, expression, chains in generators:
        included = protein_chains.intersection(chains)
        if name != assembly_id or not included:
            continue
        for operations in operation_ids(expression):
            transform = IDENTITY
            for operation in operations:
                if operation not in transforms:
                    raise ValueError(f'missing assembly operation {operation!r}')
                transform = transform.combine(transforms[operation])
            for label in sorted(included):
                copies = images.setdefault(label, [])
                if not any(transform.approx(old, 1e-8) for old in copies):
                    copies.append(transform)
    if not any(image.approx(IDENTITY, 1e-8) for image in images[chain]):
        # Keep the chosen copy in the deposited coordinate frame.
        anchor = images[chain][0].inverse()
        images = {label: [anchor.combine(image) for image in copies]
                  for label, copies in images.items()}
    return assembly_id, images


def prepare_receptors(receptor, chain, assembly_id, directory):
    block = gemmi.cif.read(str(receptor)).sole_block()
    atom = block.get_mmcif_category(ATOM_SITE, raw=True)
    required = {'group_PDB', 'id', 'label_asym_id', 'auth_asym_id', 'label_entity_id',
                'pdbx_PDB_model_num', *XYZ}
    if not required <= atom.keys() or not atom['id']:
        raise ValueError('receptor needs a complete PDB mmCIF atom_site table')
    entities = {row.str(0) for row in block.find('_entity_poly.', ['entity_id', 'type'])
                if row.str(1).startswith('polypeptide(')}
    model = atom['pdbx_PDB_model_num'][0]
    sites = {}
    authors = {}
    for i, kind in enumerate(atom['group_PDB']):
        if kind != 'ATOM' or atom['pdbx_PDB_model_num'][i] != model:
            continue
        if entities and gemmi.cif.as_string(atom['label_entity_id'][i]) not in entities:
            continue
        label = gemmi.cif.as_string(atom['label_asym_id'][i])
        author = gemmi.cif.as_string(atom['auth_asym_id'][i])
        sites.setdefault(label, []).append(i)
        if not author or authors.setdefault(label, author) != author:
            raise ValueError(f'protein label chain {label!r} needs one author chain ID')
    if chain not in sites:
        raise ValueError(f'no first-model protein ATOM records for label chain {chain!r}')
    selected, images = assembly_images(block, set(sites), chain, assembly_id)
    reserved = set(authors.values()) | sites.keys()
    aliases = (f'FD{i}' for i in range(1, len(reserved) + sum(map(len, images.values())) + 1)
               if f'FD{i}' not in reserved)
    identity = []
    copies = []
    source_labels = {}
    source_authors = {}
    used_authors = set()
    for label in [chain, *(label for label in sites if label != chain and label in images)]:
        for image in images[label]:
            if image.approx(IDENTITY, 1e-8):
                author = authors[label] if authors[label] not in used_authors else next(aliases)
                identity.extend((i, author) for i in sites[label])
                source_labels[label] = label
                source_authors[label] = author
                used_authors.add(author)
            else:
                alias = next(aliases)
                source_labels[alias] = label
                source_authors[alias] = alias
                copies.append((label, alias, image))

    def write(name, table):
        document = gemmi.cif.Document()
        output = document.add_new_block(block.name)
        output.set_pair('_entry.id', gemmi.cif.quote(block.name))
        if entities:
            output.set_mmcif_category('_entity_poly.', block.get_mmcif_category('_entity_poly.', raw=True), raw=True)
        output.set_mmcif_category(ATOM_SITE, table, raw=True)
        document.write_file(str(directory / name))

    write('chain.cif', {key: [values[i] for i in sites[chain]] for key, values in atom.items()})
    if len(source_labels) == 1:
        return selected, source_authors, source_labels, 'chain.cif'
    identity.sort()
    table = {key: [values[i] for i, _ in identity] for key, values in atom.items()}
    table['auth_asym_id'] = [gemmi.cif.quote(author) for _, author in identity]
    used_ids = set(table['id'])
    atom_ids = (str(i) for i in range(1, len(atom['id']) + sum(len(sites[label]) for label, _, _ in copies) + 1)
                if str(i) not in used_ids)
    for label, alias, image in copies:
        for i in sites[label]:
            point = image.apply(gemmi.Position(*(gemmi.cif.as_number(atom[axis][i]) for axis in XYZ)))
            if not all(map(math.isfinite, (point.x, point.y, point.z))):
                raise ValueError(f'invalid generated coordinate for chain {label!r}')
            overrides = dict(zip(XYZ, (f'{v:.6f}' for v in (point.x, point.y, point.z))))
            overrides.update(id=next(atom_ids), label_asym_id=alias, auth_asym_id=alias)
            for key, values in table.items():
                values.append(overrides.get(key, atom[key][i]))
    write('assembly.cif', table)
    return selected, source_authors, source_labels, 'assembly.cif'


def pockets(path, author):
    results = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            values = {key.strip(): value for key, value in row.items()}
            center = [float(values[f'center_{axis}']) for axis in 'xyz']
            if not all(map(math.isfinite, center)):
                raise ValueError(f'invalid pocket center in {path.name}')
            members = [item.rpartition('_')[0] for item in values['residue_ids'].split()]
            results.append({'rank': int(values['rank']), 'center': center, 'residues': len(members),
                            'selected_chain_residues': members.count(author)})
    return sorted(results, key=lambda row: row['rank'])


def predict(prank, receptor, directory, threads, author):
    label = receptor.removesuffix('.cif')
    output = directory / label
    started = perf_counter()
    process = subprocess.run(['bash', str(prank), 'predict', '-f', str(directory / receptor),
                              '-o', str(output), '-threads', str(threads), '-visualizations', '0'],
                             text=True, capture_output=True, check=False)
    seconds = perf_counter() - started
    if process.returncode:
        detail = process.stderr.strip() or process.stdout.strip()
        raise ValueError(f'P2Rank failed for {receptor}: {detail}')
    return pockets(output / f'{receptor}_predictions.csv', author), seconds


def run(args):
    prank = args.prank or (LOCAL_PRANK if LOCAL_PRANK.is_file() else shutil.which('prank'))
    if prank is None or not Path(prank).is_file():
        raise ValueError('provide the P2Rank launcher with --prank')
    output = args.out_dir.absolute()
    output.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            work = Path(temporary)
            started = perf_counter()
            assembly, authors, labels, receptor = prepare_receptors(args.receptor, args.chain, args.assembly, work)
            prep_seconds = perf_counter() - started
            sites, detection_seconds = predict(Path(prank).resolve(), receptor, work, args.threads, authors[args.chain])
            site = next((row for row in sites if row['selected_chain_residues'] > 0 and
                         2 * row['selected_chain_residues'] >= row['residues']), None)
            if receptor == 'assembly.cif' and site is None:
                receptor = 'chain.cif'
                single, seconds = predict(Path(prank).resolve(), receptor, work, args.threads, authors[args.chain])
                detection_seconds += seconds
                site = next(iter(single), None)
            if site is None:
                raise ValueError(f'P2Rank found no pocket on label chain {args.chain!r}')
            report = {'receptor': receptor, 'source_receptor': str(args.receptor.resolve()),
                      'assembly_id': assembly, 'label_chain': args.chain,
                      'docking_chain': args.chain if receptor == 'chain.cif' else None,
                      'assembly_label_sources': labels, 'pocket': site, 'center': site['center'],
                      'preparation_seconds': prep_seconds, 'pocket_prediction_seconds': detection_seconds}
            (work / 'site.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            (work / receptor).replace(output / receptor)
            (work / ('chain' if receptor == 'chain.cif' else 'assembly') / f'{receptor}_predictions.csv').replace(
                output / 'pockets.csv')
            (work / 'site.json').replace(output / 'site.json')
    except BaseException:
        shutil.rmtree(output)
        raise
    print(json.dumps({**report, 'site_manifest': str(output / 'site.json')}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receptor', required=True, type=Path)
    parser.add_argument('--chain', required=True, help='Protein mmCIF label_asym_id')
    parser.add_argument('--assembly', help='PDB assembly ID (default first assembly containing the chain)')
    parser.add_argument('--prank', type=Path, help='Path to the P2Rank launcher')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out-dir', required=True, type=Path, help='New directory for receptor and site files')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f'fixed-dock-site: {error}\n')


if __name__ == '__main__':
    main()
