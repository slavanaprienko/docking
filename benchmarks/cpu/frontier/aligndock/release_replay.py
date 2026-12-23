"""Run the published 0.13.0 source/native package on the complete AlignDockBench panel."""
import json,subprocess,sys,time,shutil,tempfile,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem
import numpy as np

root=Path('build/frontier').resolve()
release=Path('build/ship013/proof/docking-0.13.0-source').resolve()
python=Path(sys.executable).absolute()
rows=json.loads((root/'aligndock-roster.json').read_text())
rows.sort(key=lambda r:hashlib.sha256(('aligndock-v1-'+r['key']).encode()).digest())

def run(row):
    key=row['key']
    source=root/'inputs/aligndock'/key
    output=root/'aligndock-runs/release013'/key
    output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists():return key,'cached'
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'out'
        start=time.perf_counter()
        status=subprocess.run([str(python),str(release/'bin/docking'),'cpu','--rosette','--threads','1','--seed','17','--receptor',str(source/'protein.pdb'),'--site',str(source/'site.sdf'),'--ligand',str(source/'query.sdf'),'--out-dir',str(d)],cwd=release,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300).returncode
        elapsed=time.perf_counter()-start
        same=False
        if status==0:
            shutil.copyfile(d/'poses/ligand-1-poses.sdf',output/'poses.sdf')
            baseline=root/'aligndock-runs/baseline'/key
            a=Chem.SDMolSupplier(str(baseline/'poses.sdf'))[0]
            b=Chem.SDMolSupplier(str(output/'poses.sdf'))[0]
            same=Chem.MolToSmiles(a)==Chem.MolToSmiles(b) and np.array_equal(a.GetConformer().GetPositions(),b.GetConformer().GetPositions())
        outcome=dict(status=status,seconds=elapsed,same_pose=bool(same))
        (output/'result.json').write_text(json.dumps(outcome))
        if same:
            score=json.loads((baseline/'score.json').read_text())
            score.update(outcome)
            (output/'score.json').write_text(json.dumps(score))
    return key,status,same,round(elapsed,3)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(run,rows,chunksize=2):print(*r,flush=True)
