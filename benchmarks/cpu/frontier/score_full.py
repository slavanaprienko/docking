"""Score full non-PoseX panels with the pinned CPU study's physical endpoint."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,json,sys,time,tempfile
import numpy as np
import pandas as pd
from rdkit import Chem
from posebusters import PoseBusters
from posebusters.tools.loading import safe_load_mol,safe_supply_mols
from posebusters.modules.rmsd import check_rmsd

root=Path('build/frontier');fields=next(csv.reader(open('benchmarks/independent/outcomes.csv')))[6:]
buster=None

def score(row):
    global buster
    panel,key=row['panel'],row['key']; dest=root/'full-pools'/panel/key; result=dest/'result.json'; output=dest/'score.json'
    if output.exists() or not result.exists():return
    meta=json.loads(result.read_text())
    if meta['status']:
        value=dict(geometry=False,joint=False,**meta)
    else:
        prior=root/'released'/panel/key
        pred=Chem.SDMolSupplier(str(dest/'poses.sdf'))[0]
        old=Chem.SDMolSupplier(str(prior/'poses.sdf'))[0] if (prior/'poses.sdf').exists() else None
        if old is not None and pred is not None and Chem.MolToSmiles(old)==Chem.MolToSmiles(pred) and np.array_equal(old.GetConformer().GetPositions(),pred.GetConformer().GetPositions()):
            value=json.loads((prior/'score.json').read_text());value.update(meta);value['replayed']=True
        else:
            try:
                if buster is None:
                    buster=PoseBusters(config='redock',top_n=None,max_workers=0)
                    buster.config['loading']['mol_true']['load_all']=True
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/'pose.sdf'
                    pred.SetProp('_Name','')
                    Chem.MolToMolFile(pred,str(path))
                    data=pd.DataFrame([dict(mol_pred=str(path),mol_true=str(root/'answers'/panel/key/'truth.sdf'),
                                            mol_cond=str(root/'inputs'/panel/key/'protein.pdb'))])
                    truth=safe_load_mol(root/'answers'/panel/key/'truth.sdf',**buster.config['loading']['mol_true'])
                    loaded=next(safe_supply_mols(path,**buster.config['loading']['mol_pred']))
                    rmsd=float(check_rmsd(loaded,truth)['results']['rmsd'])
                    g=bool(np.isfinite(rmsd)and 0<=rmsd<=2)
                    flags={}
                    if g:
                        r=buster.bust_table(data,full_report=True).iloc[0]
                        rmsd=float(r.rmsd)if pd.notna(r.rmsd)else float('nan')
                        g=bool(np.isfinite(rmsd)and 0<=rmsd<=2)
                        flags={k:bool(pd.notna(r[k])and r[k])for k in fields}
                value=dict(rmsd=rmsd if np.isfinite(rmsd)else None,geometry=g,joint=bool(g and len(flags)==len(fields)and all(flags.values())),flags=flags,**meta)
            except Exception as e:value=dict(error=repr(e),geometry=False,joint=False,**meta)
    temp=output.with_suffix('.tmp');temp.write_text(json.dumps(value));temp.replace(output)
    return panel,key,value['joint']

if __name__=='__main__':
    wanted=set(sys.argv[1:]); rows=[r for r in json.loads((root/'roster.json').read_text())if r['panel'] in wanted]
    with ProcessPoolExecutor(2) as pool:
        while True:
            pending=[r for r in rows if not (root/'full-pools'/r['panel']/r['key']/'score.json').exists()]
            if not pending:break
            available=[r for r in pending if (root/'full-pools'/r['panel']/r['key']/'result.json').exists()]
            for result in pool.map(score,available,chunksize=2):
                if result is not None:print(*result,flush=True)
            if not available:time.sleep(10)
