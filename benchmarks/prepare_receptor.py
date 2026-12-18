"""Annotate protein-only histidine states for the Fixed Dock receptor reader."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import version
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from string import ascii_letters, digits
from time import perf_counter

import gemmi
import numpy as np

from propka.run import single


MOLECULAR = 'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split()
HISTIDINES = {'HIS', 'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP'}
METALS = {'MG', 'MN', 'ZN', 'CA', 'FE', 'CU', 'CO', 'NI', 'NA', 'K'}
HIS_COORDINATORS = {'MN', 'ZN', 'FE', 'CU', 'CO', 'NI'}
RING = ('CG', 'ND1', 'CD2', 'CE1', 'NE2')
TAG = '_fixed_dock_histidine.'
SCHEMA = '_fixed_dock_prep.'
FIELDS = ('group_PDB', 'type_symbol', 'label_atom_id', 'label_comp_id', 'label_asym_id',
          'label_entity_id', 'label_seq_id', 'label_alt_id', 'Cartn_x', 'Cartn_y', 'Cartn_z',
          'occupancy', 'pdbx_PDB_model_num', 'auth_asym_id', '?pdbx_PDB_ins_code')


@dataclass(frozen=True)
class Atom:
    key: tuple[str, str, str]
    name: str
    code: str
    element: str
    xyz: np.ndarray
    alt: str
    occupancy: np.float32
    metal: bool


def sha(path):
    with Path(path).open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def read_selected(block, chain):
    entities = {r.str(0) for r in block.find('_entity_poly.', ('entity_id', 'type'))
                if r.str(1).startswith('polypeptide(')}
    rows = block.find('_atom_site.', FIELDS)
    if not rows or not len(rows):
        raise ValueError('receptor has no required atom-site rows')
    model = rows[0].str(12)
    authors = {r.str(13) for r in rows if r.str(4) == chain and r.str(5) in entities}
    totals = defaultdict(lambda: defaultdict(lambda: np.float32(0)))
    possible = []
    for r in rows:
        if r.str(12) != model:
            continue
        label, seq, element = r.str(4), r.str(6), r.str(1).upper()
        protein = r.str(5) in entities or (not entities and r.str(0) == 'ATOM')
        metal = r.str(0) == 'HETATM' and element in METALS
        if not (protein and (not chain or label == chain) or metal and (not chain or r.str(13) in authors)):
            continue
        alt = r.str(7)
        try:
            occupancy = np.float32(r.str(11))
        except ValueError:
            occupancy = np.float32(1)
        if occupancy <= 0:
            continue
        key = (label, seq, r.str(14) if r.has(14) else '')
        xyz = np.array([r.str(i) for i in (8, 9, 10)], dtype=np.float32)
        if not np.isfinite(xyz).all():
            raise ValueError('non-finite receptor coordinates')
        if alt:
            totals[key][alt] += occupancy
        possible.append(Atom(key, r.str(2), r.str(3), element, xyz, alt, occupancy, metal))
    selected = {key: max(sorted(alternates), key=alternates.get) for key, alternates in totals.items()}
    seen, atoms = set(), []
    for atom in possible:
        ident = (atom.key, atom.name)
        if ident in seen or (atom.alt and atom.alt != selected[atom.key]):
            continue
        seen.add(ident)
        if atom.element not in ('H', 'D'):
            atoms.append(atom)
    if not any(not a.metal for a in atoms):
        raise ValueError('selected receptor has no heavy protein atoms')
    return model, atoms


def provider_pdb(atoms):
    aliases, residues, nres = {}, {}, defaultdict(int)
    lines = []
    reverse = {}
    original = None
    skipped = set()
    for a in atoms:
        name = 'HIS' if a.code in HISTIDINES else a.code
        if a.metal or name not in MOLECULAR:
            skipped.add((a.key, a.code))
            continue
        chain = a.key[0]
        if chain != original and original is not None:
            lines.append('TER\n')
        original = chain
        if chain not in aliases:
            if len(aliases) >= len(ascii_letters + digits):
                raise ValueError('chain count exceeds PDB interchange capacity')
            aliases[chain] = (ascii_letters + digits)[len(aliases)]
        alias = aliases[chain]
        if a.key not in residues:
            nres[alias] += 1
            residues[a.key] = (alias, nres[alias])
            reverse[residues[a.key]] = a.key
        _, number = residues[a.key]
        serial = len(lines) + 1
        if number > 9999 or serial > 99999 or np.max(np.abs(a.xyz)) >= 999:
            raise ValueError('receptor exceeds PDB interchange field size')
        atom_name = f' {a.name:3s}' if len(a.name) < 4 and len(a.element) == 1 else f'{a.name:4s}'
        x, y, z = a.xyz
        lines.append(f'ATOM  {serial:5d} {atom_name} {name:3s} {alias}{number:4d}    '
                     f'{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {a.element:>2s}\n')
    if not reverse:
        raise ValueError('no usable standard protein residue for pKa provider')
    return ''.join([*lines, 'TER\n', 'END\n']), reverse, sorted(skipped)


def provider(atoms):
    pdb, reverse, skipped = provider_pdb(atoms)
    start = perf_counter()
    prot = single('protein-only.pdb', optargs=('--log-level', 'ERROR'), stream=StringIO(pdb), write_pka=False)
    runtime = (perf_counter() - start) * 1000
    values = {}
    for group in prot.conformations['AVR'].get_titratable_groups():
        if group.type != 'HIS':
            continue
        residue = reverse[(group.atom.chain_id, group.atom.res_num)]
        if residue in values:
            raise ValueError('pKa provider returned a duplicated histidine')
        pka = group.pka_value
        coupled = (group.coupled_titrating_group is not None or bool(group.non_covalently_coupled_groups)
                   or bool(group.covalently_coupled_groups))
        values[residue] = (pka if isfinite(pka) and 0 <= pka <= 14 else None, coupled)
    return values, runtime, skipped


def partner_roles(atom):
    if atom.element == 'O':
        return (atom.code, atom.name) in {('SER', 'OG'), ('THR', 'OG1'), ('TYR', 'OH')}, True
    if atom.element == 'N':
        if atom.code in HISTIDINES and atom.name in ('ND1', 'NE2'):
            return False, False
        return not (atom.code == 'PRO' and atom.name == 'N'), False
    return False, atom.element == 'S' and atom.code in {'MET', 'MSE'}


def outward(atom, neighbors):
    direction = []
    for n in neighbors:
        difference = atom - n
        norm = float(np.linalg.norm(difference))
        if not .90 <= norm <= 1.80:
            return None
        direction.append(difference / norm)
    axis = direction[0] + direction[1]
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > .10 else None


def contact_support(point, axis, coords, masks, own):
    delta = coords - point
    squared = np.sum(delta * delta, axis=1)
    in_range = (squared >= 2.45**2) & (squared <= 3.65**2) & ~own
    distance = np.sqrt(squared[in_range])
    cosine = (delta[in_range] @ axis) / distance
    weight = np.exp(-((distance - 2.92) / .44)**2) * np.clip(cosine, 0, 1)
    return tuple(float(np.max(weight * mask[in_range], initial=0)) for mask in masks)


def state_inventory(atoms, values, pH):
    groups = defaultdict(dict)
    every = np.array([a.xyz for a in atoms])
    roles = np.asarray([partner_roles(a) for a in atoms], dtype=bool).T
    metals = np.array([a.metal and a.element in HIS_COORDINATORS for a in atoms])
    for a in atoms:
        if a.code in HISTIDINES:
            groups[a.key][a.name] = a.xyz
    output = []
    for key, names in groups.items():
        pka, coupled = values.get(key, (None, False))
        hip = 1 / (1 + 10**(pH - pka)) if pka is not None else None
        row = dict(identity=key, pka=pka, coupled=coupled, cation_fraction=hip, state=None)
        if any(a not in names for a in RING):
            output.append(dict(row, reason='incomplete-selected-ring'))
            continue
        nd1, ne2 = names['ND1'], names['NE2']
        delta_axis = outward(nd1, (names['CG'], names['CE1']))
        epsilon_axis = outward(ne2, (names['CD2'], names['CE1']))
        if delta_axis is None or epsilon_axis is None:
            output.append(dict(row, reason='invalid-selected-ring-bonds'))
            continue
        own = np.array([a.key == key for a in atoms])
        d_accept, d_donate = contact_support(nd1, delta_axis, every, roles, own)
        e_accept, e_donate = contact_support(ne2, epsilon_axis, every, roles, own)
        # Roles are matched from the surroundings into each prospective ring role.
        hid_support = d_donate + e_accept
        hie_support = e_donate + d_accept
        nd_metal = bool(np.any(np.linalg.norm(every[metals] - nd1, axis=1) <= 2.70))
        ne_metal = bool(np.any(np.linalg.norm(every[metals] - ne2, axis=1) <= 2.70))
        if nd_metal and ne_metal:
            state, reason = None, 'dual-metal-neighborhood-unresolved'
        elif nd_metal or ne_metal:
            state, reason = ('HIE' if nd_metal else 'HID'), 'one-metal-coordinating-acceptor'
        elif hip is not None and hip >= .75 and not coupled:
            state, reason = 'HIP', 'pKa-cation-majority'
        elif hie_support > hid_support + .15:
            state, reason = 'HIE', 'local-neutral-receptor-contacts'
        else:
            state, reason = 'HID', 'conservative-neutral-default'
        output.append(dict(row, state=state, reason=reason, hid_support=hid_support, hie_support=hie_support,
                           nd1_metal=nd_metal, ne2_metal=ne_metal, nd1_A=nd1.tolist(), ne2_A=ne2.tolist()))
    return output


def write_overlay(document, source, output, rows, model, pH, policy):
    block = document.sole_block()
    if block.find_mmcif_category(TAG) or block.find_value(SCHEMA + 'schema'):
        raise ValueError('source already contains a Fixed Dock histidine annotation')
    block.set_pair(SCHEMA + 'schema', 'histidine-v1')
    block.set_pair(SCHEMA + 'pH', str(pH))
    block.set_pair(SCHEMA + 'policy', policy)
    block.set_pair(SCHEMA + 'source_sha256', sha(source))
    selected = [r for r in rows if r['state']]
    if selected:
        loop = block.init_loop(TAG, ('model', 'label_asym_id', 'label_seq_id', 'pdbx_PDB_ins_code', 'state'))
        for row in selected:
            asym, seq, insert = row['identity']
            state = row['state']
            if policy == 'delta-control':
                state = 'HID'
            elif policy == 'swap-control' and not (row['nd1_metal'] or row['ne2_metal']):
                state = {'HID': 'HIE', 'HIE': 'HID', 'HIP': 'HIP'}[state]
            loop.add_row([gemmi.cif.quote(model), gemmi.cif.quote(asym), gemmi.cif.quote(seq),
                          gemmi.cif.quote(insert) if insert else '?', state])
    with Path(output).open('x') as f:
        f.write(document.as_string())


def render_profiles(source, chain, profiles, *, use_provider=True):
    if any(not 0 <= pH <= 14 for pH in profiles):
        raise ValueError('requested receptor pH outside 0–14')
    start = perf_counter()
    document = gemmi.cif.read_file(str(source))
    model, atoms = read_selected(document.sole_block(), chain)
    histidine_count = len({a.key for a in atoms if a.code in HISTIDINES})
    values, provider_ms, skipped = provider(atoms) if use_provider and histidine_count else ({}, 0., [])
    raw_document = document.as_string()
    report, files = {}, {}
    for pH, outputs in profiles.items():
        inventory = state_inventory(atoms, values, pH)
        for policy, output in outputs.items():
            copy = gemmi.cif.read_string(raw_document)
            write_overlay(copy, source, output, inventory, model, pH, policy)
            files[str(output)] = sha(output)
        report[str(pH)] = inventory
    return dict(source=str(source), source_hash=sha(source), chain=chain, model=model,
                profiles=report, provider='PROPKA-' + version('propka') if use_provider else 'none',
                provider_ms=provider_ms, elapsed_ms=(perf_counter() - start) * 1000,
                skipped_provider_residues=skipped, outputs=files)


def render(source, chain, pH, outputs, *, use_provider=True):
    report = render_profiles(source, chain, {pH: outputs}, use_provider=use_provider)
    report['pH'] = pH
    report['histidines'] = report.pop('profiles')[str(pH)]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('receptor', type=Path)
    p.add_argument('--chain', default='')
    p.add_argument('--pH', type=float, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(render(args.receptor, args.chain, args.pH, {'protein-pH': args.out}), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
