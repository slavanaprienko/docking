"""Measure geometric coverage at successive selection stages of frozen training-independent candidate archives."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from rdkit import Chem
from docking.refine.prediction import candidates

root=Path('build/frontier');out=root/'archive-oracle';out.mkdir(exist_ok=True)

def run(row):
    panel,key=row['panel'],row['key'];source=root/'pools'/panel/key;dest=out/panel/key;dest.mkdir(parents=True,exist_ok=True);file=dest/'coverage.json'
    if file.exists():return json.loads(file.read_text())
    try:
        with np.load(source/'pool.npz')as z:
            xyz=z['poses_A'];ev=z['evidence'];pr=z['preference'];ranked=z['ranked_indices']
        query=Chem.SDMolSupplier(str(source/'released.sdf'))[0];truth=Chem.SDMolSupplier(str(root/'answers'/panel/key/'truth.sdf'))[0]
        matches=truth.GetSubstructMatches(query,uniquify=False,useChirality=True,maxMatches=256)
        if not matches:matches=truth.GetSubstructMatches(query,uniquify=False,maxMatches=256)
        if not matches:raise ValueError('No exact query-to-reference atom mapping')
        points=truth.GetConformer().GetPositions();rmsd=np.full(len(xyz),np.inf)
        for mapping in matches:
            delta=xyz-points[np.asarray(mapping)];rmsd=np.minimum(rmsd,np.sqrt(np.square(delta).sum(2).mean(1)))
        retained=candidates(ev,pr)
        value=dict(panel=panel,key=key,site=row['site'],full=int((rmsd<=2).any()),retained=int((rmsd[retained]<=2).any()),
                   native24=int((rmsd[ranked]<=2).any()),native9=int((rmsd[ranked[:9]]<=2).any()),count=len(xyz),near=int((rmsd<=2).sum()))
    except Exception as error:value=dict(panel=panel,key=key,error=repr(error))
    file.write_text(json.dumps(value));return value
if __name__=='__main__':
    rows=json.loads((root/'pilot-roster.json').read_text());groups=defaultdict(list)
    with ProcessPoolExecutor(2)as pool:
        for r in pool.map(run,rows,chunksize=3):groups[r['panel']].append(r)
    for panel,rows in groups.items():
        valid=[r for r in rows if 'error'not in r]
        print(panel,len(rows),'mapped',len(valid),'full/retained/native24/native9',*[sum(r[k]for r in valid) for k in ('full','retained','native24','native9')],flush=True)
