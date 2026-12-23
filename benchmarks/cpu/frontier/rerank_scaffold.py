"""Use inferred template scaffold correspondence to select among frozen poses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
from rdkit import Chem
from docking.gpu.lodestar import match_scores
from docking.site import site_coordinates

root=Path('build/frontier')

def run(row):
    panel,key=row['panel'],row['key'];source=root/'inputs'/panel/key;released=root/'released'/panel/key;out=root/'rerank-scaffold'/panel/key
    out.mkdir(parents=True,exist_ok=True);dest=out/'selection.json'
    if dest.exists():return key,'cached'
    if not row['site'] or not (released/'poses.sdf').exists():
        dest.write_text(json.dumps(dict(coverage=0,choices={str(k):1 for k in (0.,.25,.5,.8,1.2)})));return key,'control'
    try:
        mols=list(Chem.SDMolSupplier(str(released/'poses.sdf')))
        xyz=np.stack([m.GetConformer().GetPositions()for m in mols]);points,els=site_coordinates(source/'site.sdf',with_elements=True)
        ref=Chem.RWMol();conf=Chem.Conformer(len(points))
        for i,(point,z)in enumerate(zip(points,els)):
            ref.AddAtom(Chem.Atom(int(z)));conf.SetAtomPosition(i,list(map(float,point)))
        ref.AddConformer(conf);quality,coverage=match_scores(mols[0],ref.GetMol(),xyz)
        values=4*coverage*(quality-quality.mean());cost=np.log1p(np.arange(len(xyz)))
        choices={str(k):int(np.argmax(values-k*cost))+1 for k in (0.,.25,.5,.8,1.2)}
        dest.write_text(json.dumps(dict(coverage=coverage,scaffold=quality.tolist(),choices=choices)))
        return key,'ok',coverage
    except Exception as error:
        dest.write_text(json.dumps(dict(coverage=0,choices={str(k):1 for k in (0.,.25,.5,.8,1.2)},error=repr(error))))
        return key,'fallback',repr(error)
if __name__=='__main__':
    rows=[r for r in json.loads((root/'roster.json').read_text())if r['panel']=='astex']
    with ProcessPoolExecutor(1)as pool:
        for result in pool.map(run,rows,chunksize=3):print(*result,flush=True)
