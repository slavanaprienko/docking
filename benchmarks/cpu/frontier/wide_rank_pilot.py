"""Apply the existing Trim chemical and physical ranker to all native candidates."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,time
import numpy as np
from rdkit import Chem
from docking.refine import precision as P,rosette
from docking.site import site_coordinates

root=Path('build/frontier');model=Path('benchmarks/weights/refinement').resolve();libpath=Path('build/libdocking-rigid.dylib').resolve()
variants=('base','wide','wide-direct','site-early','wide-site')

def run(row):
    panel,key=row['panel'],row['key'];source=root/'pools'/panel/key;out=root/'wide-rank-pilot'/panel/key;out.mkdir(parents=True,exist_ok=True);dest=out/'result.json'
    if dest.exists():return panel,key,'cached'
    start=time.perf_counter()
    try:
        with np.load(source/'pool.npz')as f:pool=dict(f)
        x,e,ev,pr,names,base,ranked=P.validate(pool);rec=source/'receptor.cif';lig=source/'ligand.cif';native=P.library(libpath)
        mol=Chem.SDMolSupplier(str(source/'released.sdf'))[0];elements=np.array([a.GetAtomicNum()for a in mol.GetAtoms()])
        if min(len(base),len(ranked))<24:
            for name in variants:Chem.MolToMolFile(mol,str(out/(name+'.sdf')))
            dest.write_text(json.dumps(dict(status=0,seconds=time.perf_counter()-start)));return panel,key,'small'
        ids=np.arange(len(x));cold=P.candidates(ev,pr)
        table=P.physics.encode(rec,lig,tuple(names),x,native=native).matrix().astype(np.float16).astype(float)
        linear=(table*np.sqrt(25./len(names)))@P.coefficients(model);relative=np.clip((linear-linear[cold].mean())/max(linear[cold].std(),.08),-2.5,2.5)
        atom=P.choice.shift(rec,lig,pool,ids,model/'choice',None,native=native,threads=1)
        site=np.zeros(len(x))
        if row['site']:
            points,els=site_coordinates(root/'inputs'/panel/key/'site.sdf',with_elements=True);site=rosette.Rosette(points,els).adjustment(x,elements)
        correction=atom+.45*relative+site
        def select(ids,delta):
            return ids[P.cover(native,x[ids],(ev[ids]+delta[ids])[None],(pr[ids]+delta[ids])[None])[0,0]]
        full=P.candidates(ev+correction,pr+correction);early=P.candidates(ev+site,pr+site);strong=P.candidates(ev+correction+site,pr+correction+site)
        picks=np.array([select(cold,correction),select(full,correction),np.argmax(pr+correction),select(early,correction),select(strong,correction)])
        unique,inverse=np.unique(picks,return_inverse=True);moved,_=P.rigid.adjust(rec,lig,names,x[unique].astype(float),model/'rigid',library_path=libpath)
        for name,coords in zip(variants,moved[inverse]):
            copy=Chem.Mol(mol)
            for i,p in enumerate(coords):copy.GetConformer().SetAtomPosition(i,p)
            Chem.MolToMolFile(copy,str(out/(name+'.sdf')))
        dest.write_text(json.dumps(dict(status=0,seconds=time.perf_counter()-start,choices=dict(zip(variants,map(int,picks))))));return panel,key,'ok'
    except Exception as ex:dest.write_text(json.dumps(dict(status=1,error=repr(ex))));return panel,key,'failed',repr(ex)

if __name__=='__main__':
    rows=json.loads((root/'pilot-roster.json').read_text())
    with ProcessPoolExecutor(2)as pool:
        for r in pool.map(run,rows,chunksize=2):print(*r,flush=True)
    (root/'wide-rank-pilot/finished').touch()
