"""Evaluate all saved poses using the published CPU benchmark endpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

import pandas as pd
from posebusters import PoseBusters
from posebusters.modules.rmsd import check_rmsd
from posebusters.tools.loading import safe_load_mol, safe_supply_mols
from rdkit import Chem


CONFIG_SHA256 = '72e8ae64aab94a3d3c3ac533aca0fe93840e9837c22a599c9490b332c637c998'
FLAGS = next(csv.reader((Path(__file__).parents[1] / 'independent/outcomes.csv').open()))[6:]
BUSTER = None


def verifier():
    global BUSTER
    if BUSTER is None:
        BUSTER = PoseBusters(config='redock', top_n=None, max_workers=0)
        BUSTER.config['loading']['mol_true']['load_all'] = True
        encoded = json.dumps(BUSTER.config, sort_keys=True, allow_nan=False, ensure_ascii=True,
                             separators=(',', ':')) + '\n'
        assert hashlib.sha256(encoded.encode()).hexdigest() == CONFIG_SHA256
    return BUSTER


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def within(value):
    return value is not None and 0 <= value <= 2


def geometry(job):
    root, panel, key = job
    directory = root / 'released' / panel / key
    destination = root / 'oracle-physical' / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / 'geometry.json'
    if output.exists():
        return json.loads(output.read_text())
    baseline = json.loads((directory / 'score.json').read_text())
    status = json.loads((directory / 'result.json').read_text())['status']
    answer = root / 'answers' / panel / key / 'truth.sdf'
    result = dict(key=key, status=status, first_joint=baseline['joint'], first_geometry=baseline['geometry'], poses=[])
    if not status:
        buster = verifier()
        # Use precisely the verifier's input serialization, loading and RMSD
        # implementation. Reusing the loaded reference saves work for nine poses.
        truth = safe_load_mol(answer, **buster.config['loading']['mol_true'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pose.sdf'
            for index, mol in enumerate(Chem.SDMolSupplier(str(directory / 'poses.sdf')), 1):
                rmsd = None
                if mol is not None:
                    try:
                        mol.SetProp('_Name', '')
                        Chem.MolToMolFile(mol, str(path))
                        pred = next(safe_supply_mols(path, **buster.config['loading']['mol_pred']))
                        rmsd = finite(check_rmsd(pred, truth)['results']['rmsd'])
                    except Exception:
                        pass
                result['poses'].append(dict(rank=index, rmsd=rmsd, geometry=within(rmsd)))
        first = result['poses'][0]['rmsd'] if result['poses'] else None
        old = baseline.get('rmsd')
        result['first_rmsd_matches'] = (first is None and old is None) or (
            first is not None and old is not None and abs(first - old) < 1e-6)
    output.write_text(json.dumps(result, allow_nan=False))
    return result


def physical(job):
    root, panel, key = job
    directory = root / 'released' / panel / key
    destination = root / 'oracle-physical' / panel / key
    output = destination / 'score.json'
    if output.exists():
        return json.loads(output.read_text())
    result = json.loads((destination / 'geometry.json').read_text())
    if result['status']:
        output.write_text(json.dumps(result))
        return result
    baseline = json.loads((directory / 'score.json').read_text())
    buster = verifier()
    ref = root / 'answers' / panel / key / 'truth.sdf'
    receptor = root / 'inputs' / panel / key / 'protein.pdb'
    poses = Chem.SDMolSupplier(str(directory / 'poses.sdf'))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'pose.sdf'
        for record in result['poses']:
            rank = record['rank']
            if rank == 1:
                record.update(baseline)
                record['verification'] = 'published'
                continue
            if record['rmsd'] is not None and not record['geometry'] and result['first_rmsd_matches']:
                # No physical flag can turn an RMSD miss into a joint hit.
                record.update(joint=False, verification='rmsd')
                continue
            try:
                mol = poses[rank - 1]
                mol.SetProp('_Name', '')
                Chem.MolToMolFile(mol, str(path))
                data = pd.DataFrame([dict(mol_pred=str(path), mol_true=str(ref), mol_cond=str(receptor))])
                row = buster.bust_table(data, full_report=True).iloc[0]
                rmsd = finite(row.rmsd)
                flags = {flag: bool(pd.notna(row[flag]) and row[flag]) for flag in FLAGS}
                record.update(rmsd=rmsd, geometry=within(rmsd), joint=within(rmsd) and all(flags.values()),
                              flags=flags, verification='full')
            except Exception as error:
                record.update(joint=False, error=repr(error), verification='failed')
    output.write_text(json.dumps(result, allow_nan=False))
    return result


def summary(rows):
    return dict(cases=len(rows), poses=sum(len(row['poses']) for row in rows),
                first_geometry=sum(row['first_geometry'] for row in rows), first_joint=sum(row['first_joint'] for row in rows),
                top9_geometry=sum(any(p['geometry'] for p in row['poses']) for row in rows),
                top9_joint=sum(any(p.get('joint', False) for p in row['poses']) for row in rows),
                first_rmsd_mismatches=sum(not row.get('first_rmsd_matches', True) for row in rows),
                errors=sum('error' in pose for row in rows for pose in row['poses']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('panel')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    rows = [row for row in json.loads((args.root / 'roster.json').read_text()) if row['panel'] == args.panel]
    jobs = [(args.root, args.panel, row['key']) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        geometric = list(pool.map(geometry, jobs, chunksize=4))
        geometric_summary = summary(geometric)
        geometric_summary.pop('top9_joint')
        print('Geometry', json.dumps(geometric_summary), flush=True)
        if args.geometry_only:
            return
        # Prioritize cases where an alternative can improve top-1 recovery.
        by_key = {row['key']: row for row in geometric}
        jobs.sort(key=lambda job: (by_key[job[2]]['first_joint'], not any(p['geometry'] for p in by_key[job[2]]['poses']), job[2]))
        checked = []
        for row in pool.map(physical, jobs, chunksize=1):
            checked.append(row)
            if len(checked) % 50 == 0:
                print('Checked', json.dumps(summary(checked)), flush=True)
    print('Final', json.dumps(summary(checked)), flush=True)


if __name__ == '__main__':
    main()
