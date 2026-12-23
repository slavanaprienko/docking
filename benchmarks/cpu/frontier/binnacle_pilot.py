"""Apply the atom-graph ranker before the native candidate cutoff."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,time
import numpy as np
from rdkit import Chem
import torch
from docking.refine import precision as P,binnacle,rosette
from docking.site import site_coordinates

root=Path('build/frontier');model=Path('benchmarks/weights/refinement').resolve();libpath=Path('build/libdocking-rigid.dylib').resolve()
variants=('base','graph-direct','graph-site','early-0.8','early-1.6','early-3.2','graph-cover')

def run(row):
    torch.set_num_threads(1)
    panel,key=row['panel'],row['key'];source=root/'pools'/panel/key;out=root/'binnacle-pilot'/panel/key;out.mkdir(parents=True,exist_ok=True);dest=out/'result.json'
    if dest.exists():return panel,key,'cached'
    start=time.perf_counter()
    try:
        with np.load(source/'pool.npz')as f:pool=dict(f)
        x,e,ev,pr,names,base,ranked=P.validate(pool);rec=source/'receptor.cif';lig=source/'ligand.cif';native=P.library(libpath)
        mol=Chem.SDMolSupplier(str(source/'released.sdf'))[0];elements=np.array([a.GetAtomicNum()for a in mol.GetAtoms()])
        if min(len(base),len(ranked))<24:
            for name in variants:Chem.MolToMolFile(mol,str(out/(name+'.sdf')))
            dest.write_text(json.dumps(dict(status=0,seconds=time.perf_counter()-start,fallback=True)));return panel,key,'small'
        atom,edges=binnacle.atom_features(rec,lig,tuple(names),x,native=native)
        prediction,_=binnacle.scores(root/'binnacle.pt',atom,edges,e);del atom
        graph=P._scaled(prediction,.2);site=np.zeros(len(x));site_normal=np.zeros(len(x))
        if row['site']:
            points,els=site_coordinates(root/'inputs'/panel/key/'site.sdf',with_elements=True)
            scores=rosette.score(x,elements,points,np.asarray(els));site=28*(scores-scores.mean());site_normal=P._scaled(scores,.03)
        cold=P.candidates(ev,pr);orders=[];candidates=[]
        for weight in (.0,.8,1.6,3.2):
            prior=weight*graph+site
            ids=cold if weight==0 else P.candidates(ev+prior,pr+prior)
            candidates.append(ids)
        all_ids=np.unique(np.concatenate(candidates));features=P.physics.encode(rec,lig,tuple(names),x[all_ids],native=native).matrix().astype(np.float16).astype(float)
        local=P.choice.shift(rec,lig,pool,all_ids,model/'choice',None,native=native,threads=1)
        linear=(features*np.sqrt(25./len(names)))@P.coefficients(model)
        for weight,ids in zip((.0,.8,1.6,3.2),candidates):
            lookup=np.searchsorted(all_ids,ids);correction=local[lookup]+.45*P._scaled(linear[lookup])+site[ids]+weight*graph[ids]
            orders.append(ids[P.cover(native,x[ids],(ev[ids]+correction)[None],(pr[ids]+correction)[None])[0,0]])
        ids=P.candidates(ev+2*graph+site,pr+2*graph+site);direct=ids[P.cover(native,x[ids],(ev[ids]+2*graph[ids]+site[ids])[None],(pr[ids]+2*graph[ids]+site[ids])[None])[0,0]]
        picks=np.array([orders[0],np.argmax(graph),np.argmax(graph+site_normal),*orders[1:],direct]);unique,inverse=np.unique(picks,return_inverse=True)
        moved,_=P.rigid.adjust(rec,lig,names,x[unique].astype(float),model/'rigid',library_path=libpath)
        for name,coords in zip(variants,moved[inverse]):
            copy=Chem.Mol(mol)
            for i,p in enumerate(coords):copy.GetConformer().SetAtomPosition(i,p)
            Chem.MolToMolFile(copy,str(out/(name+'.sdf')))
        dest.write_text(json.dumps(dict(status=0,seconds=time.perf_counter()-start,indices=dict(zip(variants,map(int,picks))))));return panel,key,'ok'
    except Exception as ex:
        dest.write_text(json.dumps(dict(status=1,error=repr(ex))));return panel,key,'failed',repr(ex)

if __name__=='__main__':
    rows=json.loads((root/'pilot-roster.json').read_text())
    with ProcessPoolExecutor(2)as pool:
        for result in pool.map(run,rows,chunksize=2):print(*result,flush=True)
