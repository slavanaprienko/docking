"""Compare new template ranker with Rosette on identical saved candidates."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,time
import numpy as np
from rdkit import Chem
from docking.refine import precision as P, sextant, rosette
from docking.site import site_coordinates

root=Path('build/frontier');model=Path('benchmarks/weights/refinement').resolve();libpath=Path('build/libdocking-rigid.dylib').resolve()
weights=(.8,1.6,3.2)
variants=['base','sextant-0.8','sextant-1.6','sextant-3.2','sextant-replace']
def run(row):
    panel,key=row['panel'],row['key']; src=root/'pools'/panel/key; out=root/'sextant-pilot'/panel/key
    out.mkdir(parents=True,exist_ok=True)
    if (out/'finished').exists():return panel,key,'cached'
    try:
        with np.load(src/'pool.npz') as z:pool=dict(z)
        x,e,ev,pr,atoms,base,ranked=P.validate(pool)
        rec,lig=src/'receptor.cif',src/'ligand.cif'
        mol=Chem.SDMolSupplier(str(src/'released.sdf'))[0]
        if min(len(base),len(ranked))<24:
            for name in variants:Chem.MolToMolFile(mol,str(out/(name+'.sdf')))
            (out/'finished').touch();return panel,key,'small'
        z=np.array([a.GetAtomicNum()for a in mol.GetAtoms()])
        pts,els=site_coordinates(root/'inputs'/panel/key/'site.sdf',with_elements=True)
        native=P.library(libpath);ids=P.candidates(ev,pr);xyz=x[ids]
        mat=P.physics.encode(rec,lig,tuple(atoms),xyz,native=native).matrix().astype(np.float16).astype(np.float64)
        linear=.45*P._scaled((mat*np.sqrt(25./len(atoms)))@P.coefficients(model))
        choice=P.choice.shift(rec,lig,pool,ids,model/'choice',None,native=native,threads=1)
        ross=rosette.Rosette(pts,els).adjustment(xyz,z)
        learned=P._scaled(sextant.scores(root/'sextant.txt',xyz,z,pts,els,e[ids],mat),.2)
        common=choice+linear
        corr=np.stack([common+ross,*[common+ross+w*learned for w in weights],common+4*learned])
        order=P.cover(native,xyz,ev[ids][None]+corr,pr[ids][None]+corr)
        picks=ids[order[:,0]];unique,inverse=np.unique(picks,return_inverse=True)
        moved,_=P.rigid.adjust(rec,lig,atoms,x[unique].astype(float),model/'rigid',library_path=libpath)
        for name,coords in zip(variants,moved[inverse]):
            copy=Chem.Mol(mol)
            for i,p in enumerate(coords):copy.GetConformer().SetAtomPosition(i,p)
            Chem.MolToMolFile(copy,str(out/(name+'.sdf')))
        (out/'picks.json').write_text(json.dumps(dict(zip(variants,map(int,picks)))))
        (out/'finished').touch();return panel,key,'ok'
    except Exception as ex:return panel,key,'failed',repr(ex)
if __name__=='__main__':
    rows=[x for x in json.loads((root/'pilot-roster.json').read_text()) if x['site']]
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(run,rows,chunksize=2):print(*r,flush=True)
