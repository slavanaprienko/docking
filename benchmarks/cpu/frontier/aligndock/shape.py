"""Generate reference-aligned conformers from query chemistry only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,time
import numpy as np
def cdist(a,b):
    delta = a[:,None,:]-b[None,:,:]
    return np.sqrt(np.einsum('ijk,ijk->ij',delta,delta))
from rdkit import Chem
from rdkit.Chem import AllChem,rdShapeAlign

root=Path('build/frontier')
def run(row):
    key=row['key']
    source=root/'inputs/aligndock'/key
    dest=root/'aligndock-runs'/'shape'/key
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'result.json').exists():return key,'cached'
    t=time.perf_counter()
    try:
        query=Chem.SDMolSupplier(str(source/'query.sdf'))[0]
        marker=Chem.SDMolSupplier(str(source/'site.sdf'))[0]
        prepared=rdShapeAlign.PrepareConformer(marker,useColors=True)
        hydrogens=Chem.AddHs(query,addCoords=True)
        params=AllChem.ETKDGv3()
        params.randomSeed=17;params.numThreads=1;params.pruneRmsThresh=.4;params.maxIterations=120
        ids=list(AllChem.EmbedMultipleConfs(hydrogens,numConfs=10,params=params))
        if ids and AllChem.MMFFHasAllMoleculeParams(hydrogens):
            AllChem.MMFFOptimizeMoleculeConfs(hydrogens,numThreads=1,maxIters=80)
        probes=[]
        heavy=Chem.RemoveHs(hydrogens)
        for conf in heavy.GetConformers():
            trial=Chem.Mol(heavy,confId=conf.GetId())
            probes.append(trial)
        probes.append(Chem.Mol(query))
        receptor=[]
        for line in (source/'protein.pdb').read_text().splitlines():
            if line.startswith(('ATOM  ','HETATM')) and line[76:78].strip() not in ('H','D'):
                try:receptor.append([float(line[i:i+8])for i in (30,38,46)])
                except ValueError:continue
        rec=np.array(receptor)
        close=cdist(rec,marker.GetConformer().GetPositions()).min(1)<9
        rec=rec[close]
        ranked=[]
        for probe in probes:
            shape,color=rdShapeAlign.AlignMol(prepared,probe,useColors=True)
            coord=probe.GetConformer().GetPositions()
            nearest=cdist(coord,rec).min(1)
            clash=np.square(np.maximum(0,2.65-nearest)).mean()
            coverage=np.exp(-.5*((nearest-3.3)/1.2)**2).mean()
            score=shape+.65*color-3.5*clash+.1*coverage
            ranked.append((float(score),float(shape),float(color),float(clash),probe))
        ranked.sort(key=lambda r:-r[0])
        with Chem.SDWriter(str(dest/'poses.sdf')) as writer:
            for score,shape,color,clash,probe in ranked:
                probe.SetDoubleProp('shape',shape)
                probe.SetDoubleProp('color',color)
                probe.SetDoubleProp('score',score)
                writer.write(probe)
        status=0
    except Exception as exc:
        (dest/'error').write_text(repr(exc));status=1
    (dest/'result.json').write_text(json.dumps(dict(status=status,seconds=time.perf_counter()-t)))
    return key,status
if __name__=='__main__':
    rows=json.loads((root/'aligndock-roster.json').read_text())
    rows.sort(key=lambda r:hashlib.sha256(('aligndock-v1-'+r['key']).encode()).digest())
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(run,rows,chunksize=2):print(*r,flush=True)
