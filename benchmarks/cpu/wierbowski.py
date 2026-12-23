"""Build a blinded inference tree from the pinned Wierbowski archive."""
from pathlib import Path
import csv
import hashlib
import json
import sys
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

release = Path(sys.argv[1]) / 'benchmarks'
rank = {x['entry'].upper() for x in json.load(open(release/'pose_ranking/development.json'))['items']}
physics = {x['pdb'].upper() for x in csv.DictReader(open(release/'pose_refinement/physics/training.csv'))}
subset = {tuple(r.split()) for r in list(open('cd_not_training.txt'))[1:]}
assert hashlib.sha256(Path('pairs').read_bytes()).hexdigest() == '751146cdd7964f2d05cc94f8013bb6310431fd04b8f21d63e2535f5e0fdc5ee9'
root = Path("w")
rows = []
for index, line in enumerate(open('pairs')):
    rec, lig, marker = line.split()[:3]
    group = rec.split('/')[1]
    a, b = Path(rec).name[:4], Path(lig).name[:4]
    assert a != b and Path(marker).name[:4] == a
    files = [Path('wierbowski_cd')/group/Path(t).name for t in (rec, lig, marker)]
    assert all(p.is_file() for p in files)
    held = int((rec[:-8], b) in subset)
    rows.append((index, group, a, b, held, int(bool({a,b} & (rank|physics))), files))
assert len(rows) == 7970 and sum(r[4] for r in rows) == 178 and sum(r[5] for r in rows) == 441
rows.sort(key=lambda r: (-r[4],hashlib.sha256(str(r[0]).encode()).digest()))
root.mkdir(exist_ok=True)
with (root/'ledger.csv').open('w') as f:
    out = csv.writer(f, lineterminator='\n')
    out.writerow(['target','pocket','receptor','query','generalization','overlap','status'])
    for i, group, a, b, held, overlap, (rec, lig, marker) in rows[:178]:
        k = f'w{i:04d}'
        d = root/'inputs'/k
        d.mkdir(exist_ok=True,parents=True)
        status = 'included'
        try:
            mol = Chem.SDMolSupplier(str(lig))[0]
            mol.RemoveAllConformers()
            query = Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(mol)))
            params = AllChem.ETKDGv3()
            params.randomSeed = 17
            params.numThreads = 1
            params.maxIterations = 250
            if AllChem.EmbedMolecule(query,params):
                params.useRandomCoords = True
                if AllChem.EmbedMolecule(query,params):
                    raise ValueError('embedding')
            Chem.MolToMolFile(Chem.RemoveHs(query),str(d/'query.sdf'))
            site = Chem.SDMolSupplier(str(marker),sanitize=False,removeHs=False)[0]
            x = np.array([list(site.GetConformer().GetAtomPosition(t.GetIdx())) for t in site.GetAtoms() if t.GetAtomicNum()>1])
            box = [(x.min(0)+x.max(0))/2, np.maximum(20,x.max(0)-x.min(0)+8)]
            (d/'box.json').write_text(json.dumps([v.tolist() for v in box]))
            (d/'protein.pdb').write_bytes(rec.read_bytes())
            (d/'site.sdf').write_bytes(marker.read_bytes())
            ans = root/'answers'/k
            ans.mkdir(exist_ok=True,parents=True)
            (ans/'truth.sdf').write_bytes(lig.read_bytes())
        except (AttributeError,ValueError,RuntimeError) as exc:
            status = type(exc).__name__
            print(k,repr(exc),flush=True)
        out.writerow([k,group,a,b,held,overlap,status])
        f.flush()
        if held and k == f'w{rows[177][0]:04d}':
            (root/'subset.csv').write_bytes((root/'ledger.csv').read_bytes())
