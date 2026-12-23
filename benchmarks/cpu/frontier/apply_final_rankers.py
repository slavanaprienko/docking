"""Apply the trained cross-dock ranker and wide selection to stored end-to-end candidate pools."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,time,os
import numpy as np
from rdkit import Chem
from docking.refine import frontier,rosette
from docking.site import site_coordinates

root=Path('build/frontier');model=Path('benchmarks/weights/refinement');native=Path('build/libdocking-rigid.dylib')
variants=('quay','wide')

def run(row):
    panel,key=row['panel'],row['key'];source=root/'full-pools'/panel/key;dest=root/'final-rankers'/panel/key;dest.mkdir(parents=True,exist_ok=True);receipt=dest/'result.json'
    if receipt.exists():return panel,key,'cached'
    original=json.loads((source/'result.json').read_text())
    if original['status']:receipt.write_text(json.dumps(dict(status=1)));return panel,key,'failed_search'
    try:
        with np.load(source/'pool.npz')as data:pool=dict(data)
        mol=Chem.SDMolSupplier(str(source/'poses.sdf'))[0];elements=np.array([a.GetAtomicNum()for a in mol.GetAtoms()]);rec,lig=source/'receptor.cif',source/'ligand.cif'
        prior=None
        if row['site']:
            path=Path('../harbor/cases')/key[:4]/key[:4]/(key[:4]+'_ligand.sdf')if panel=='posex'else root/'inputs'/panel/key/'site.sdf'
            prior=rosette.Rosette(*site_coordinates(path,with_elements=True))
        elapsed={}
        for name in variants:
            t=time.perf_counter()
            result=frontier.predict(rec,lig,pool,model,native,inlay=prior,elements=elements,
                      quay_model=root/'quay.txt' if name=='quay'and row['site']else None,wide_rank=name=='wide',threads=1)
            m=Chem.Mol(mol)
            for i,point in enumerate(result.xyz[0]):m.GetConformer().SetAtomPosition(i,point)
            file=dest/(name+'.sdf');Chem.MolToMolFile(m,str(file));elapsed[name]=time.perf_counter()-t
            if panel=='posex':
                target=Path('../trim-final-'+name);folder=target/'frozen'/key;folder.mkdir(parents=True,exist_ok=True)
                folder.joinpath(key+'_model_ligand.sdf').write_bytes(file.read_bytes());protein=Path('../trim-frontier-posex/frozen')/key/(key+'_model_protein.pdb');folder.joinpath(key+'_model_protein.pdb').write_bytes(protein.read_bytes());folder.joinpath('winner').write_text('0')
        receipt.write_text(json.dumps(dict(status=0,seconds=elapsed)));return panel,key,'ok'
    except Exception as ex:
        receipt.write_text(json.dumps(dict(status=1,error=repr(ex))));return panel,key,'failed',repr(ex)

if __name__=='__main__':
    panels=set(sys.argv[1:]);rows=[r for r in json.loads((root/'roster.json').read_text())if r['panel']in panels]
    if 'posex'in panels:
        keys=json.loads(Path('../harbor/roster.json').read_text());rows.extend(dict(panel='posex',key=k,site=1)for k in keys)
        for name in variants:
            p=Path('../trim-final-'+name);p.mkdir(exist_ok=True);(p/'roster.json').write_text(json.dumps(keys))
    with ProcessPoolExecutor(int(os.environ.get('DOCKING_EXPERIMENT_WORKERS','2')))as pool:
        while True:
            pending=[r for r in rows if not(root/'final-rankers'/r['panel']/r['key']/'result.json').exists()]
            if not pending:break
            ready=[r for r in pending if(root/'full-pools'/r['panel']/r['key']/'result.json').exists()]
            for result in pool.map(run,ready,chunksize=2):print(*result,flush=True)
            if not ready:time.sleep(10)
    if 'posex'in panels:
        for name in variants:(Path('../trim-final-'+name)/'finished').touch()
    (root/'final-rankers'/'finished').touch()
