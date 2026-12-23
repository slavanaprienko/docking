"""Test detailed intramolecular strain on exactly the stored candidate poses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
from rdkit import Chem
from docking.refine import truss,rosette,precision as P
from docking.site import site_coordinates

root=Path('build/frontier')

def run(row):
    panel,key=row['panel'],row['key'];source=root/'inputs'/panel/key;released=root/'released'/panel/key;out=root/'rerank-strain'/panel/key;out.mkdir(parents=True,exist_ok=True);dest=out/'selection.json'
    if dest.exists():return panel,key,'cached'
    if not (released/'poses.sdf').exists():dest.write_text(json.dumps(dict(status=1)));return panel,key,'missing'
    try:
        mols=list(Chem.SDMolSupplier(str(released/'poses.sdf')));xyz=np.stack([m.GetConformer().GetPositions()for m in mols]);energy=np.asarray(json.loads((released/'ranking.jsonl').read_text().splitlines()[0])['original_energy'])
        strain,available=truss.strain(mols);cost=np.log1p(np.arange(len(mols)));correction=-np.minimum(strain,20.)
        shape=np.zeros(len(mols))
        if row['site']:
            elements=np.array([a.GetAtomicNum()for a in mols[0].GetAtoms()]);pts,els=site_coordinates(source/'site.sdf',with_elements=True);shape=P._scaled(rosette.score(xyz,elements,pts,np.asarray(els)),.03)
        values={f'strain-{w}':w*correction-cost for w in (.1,.25,.5)}
        values.update({'energy-site':P._scaled(-energy,.2)+.6*shape-.5*cost,'strain-energy-site':P._scaled(-energy,.2)+.6*shape+.25*correction-.5*cost})
        dest.write_text(json.dumps(dict(status=0,available=available,strain=strain.tolist(),choices={k:int(np.argmax(v))+1 for k,v in values.items()})));return panel,key,'ok',available
    except Exception as ex:dest.write_text(json.dumps(dict(status=1,error=repr(ex))));return panel,key,'failed',repr(ex)

if __name__=='__main__':
    roster='roster.json'if 'full'in sys.argv[1:]else'pilot-roster.json'
    rows=json.loads((root/roster).read_text())
    panels=set(sys.argv[1:]) - {'full'}
    if panels:rows=[r for r in rows if r['panel'] in panels]
    with ProcessPoolExecutor(2)as pool:
        for r in pool.map(run,rows,chunksize=2):print(*r,flush=True)
