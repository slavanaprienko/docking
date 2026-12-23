"""Evaluate a learned full-pool ranker on identical stored native candidate archives."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,time
import numpy as np
from rdkit import Chem
from docking.refine import precision as P,quay,rosette
from docking.site import site_coordinates

root=Path('build/frontier');model=Path('benchmarks/weights/refinement').resolve();libpath=Path('build/libdocking-rigid.dylib').resolve()
weights=(.8,1.6,3.2)
variants=['base','quay-direct','quay-0.8','quay-1.6','quay-3.2']
checkpoint=Path(sys.argv[1]).resolve()
checkpoint_name=checkpoint.stem

def run(row):
    panel,key=row['panel'],row['key'];source=root/('pools'if panel=='astex'else 'full-pools')/panel/key;out=root/'quay-full-rerank'/checkpoint_name/panel/key
    out.mkdir(parents=True,exist_ok=True);dest=out/'result.json'
    if dest.exists():return panel,key,'cached'
    start=time.perf_counter()
    try:
        with np.load(source/'pool.npz')as f:pool=dict(f)
        x,e,ev,pr,names,base,ranked=P.validate(pool);rec=source/'receptor.cif';lig=source/'ligand.cif';native=P.library(libpath)
        mol=Chem.SDMolSupplier(str(source/('released.sdf'if panel=='astex'else 'poses.sdf')))[0];elements=np.array([a.GetAtomicNum()for a in mol.GetAtoms()])
        if min(len(base),len(ranked))<24:
            for name in variants:Chem.MolToMolFile(mol,str(out/(name+'.sdf')))
            dest.write_text(json.dumps(dict(status=0)));return panel,key,'small'
        ids=P.candidates(ev,pr);xyz=x[ids]
        marker,els=site_coordinates(root/'inputs'/panel/key/'site.sdf',with_elements=True)
        mat=P.physics.encode(rec,lig,tuple(names),xyz,native=native).matrix().astype(np.float16).astype(float)
        atom=P.choice.shift(rec,lig,pool,ids,model/'choice',None,native=native,threads=1)
        linear=.45*P._scaled((mat*np.sqrt(25./len(names)))@P.coefficients(model))
        site=rosette.Rosette(marker,els).adjustment(xyz,elements)
        feature=quay.features(xyz,elements,marker,els,e[ids],mat,ev[ids],pr[ids],atom,linear,site)
        predicted=quay.load(str(checkpoint)).predict(feature,num_threads=1)
        correction=atom+linear+site;learned=P._scaled(predicted,.2)
        deltas=np.stack([correction,*[correction+w*learned for w in weights]])
        orders=P.cover(native,xyz,ev[ids][None]+deltas,pr[ids][None]+deltas)
        picks=np.r_[ids[orders[0,0]],ids[np.argmax(predicted)],ids[orders[1:,0]]]
        unique,inverse=np.unique(picks,return_inverse=True)
        moved,_=P.rigid.adjust(rec,lig,names,x[unique].astype(float),model/'rigid',library_path=libpath)
        for name,coords in zip(variants,moved[inverse]):
            m=Chem.Mol(mol)
            for i,p in enumerate(coords):m.GetConformer().SetAtomPosition(i,p)
            Chem.MolToMolFile(m,str(out/(name+'.sdf')))
        dest.write_text(json.dumps(dict(status=0,seconds=time.perf_counter()-start,indices=dict(zip(variants,map(int,picks))))));return panel,key,'ok'
    except Exception as ex:dest.write_text(json.dumps(dict(status=1,error=repr(ex))));return panel,key,'failed',repr(ex)

if __name__=='__main__':
    rows=[r for r in json.loads((root/'roster.json').read_text())if r['panel']in ('tide','wierbowski')]
    rows.extend(r for r in json.loads((root/'pilot-roster.json').read_text())if r['panel']=='astex' and r['site'])
    with ProcessPoolExecutor(1)as pool:
        for r in pool.map(run,rows,chunksize=2):print(*r,flush=True)
