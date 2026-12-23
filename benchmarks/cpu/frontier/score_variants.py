"""Apply the existing physical-validity verifier to alternative frozen first poses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json,os,sys,time
import numpy as np
import pandas as pd
from rdkit import Chem
from posebusters import PoseBusters
from posebusters.modules.rmsd import check_rmsd
from posebusters.tools.loading import safe_load_mol,safe_supply_mols
from cached_verification import cached_scores, pose_key

root=Path('build/frontier');experiment=root/sys.argv[1];control=sys.argv[2];panels=set(sys.argv[3:]);fields=next(csv.reader(open('benchmarks/independent/outcomes.csv')))[6:]
buster=None

def run(folder):
    global buster
    panel,key=folder.parent.name,folder.name;out=folder/'scores.json'
    if out.exists():return
    baseline=root/('full-pools'if control=='full'and panel!='astex'else 'released')/panel/key
    if not (baseline/'score.json').exists():return
    old=json.loads((baseline/'score.json').read_text());reference=root/'answers'/panel/key/'truth.sdf';receptor=root/'inputs'/panel/key/'protein.pdb'
    if buster is None:
        buster=PoseBusters(config='redock',top_n=None,max_workers=0);buster.config['loading']['mol_true']['load_all']=True
    truth=safe_load_mol(reference,**buster.config['loading']['mol_true'])
    original=Chem.SDMolSupplier(str(baseline/'poses.sdf'))[0]if (baseline/'poses.sdf').exists()else None
    saved={};cache=cached_scores(panel,key)if experiment.name.startswith(('synthesis','release-replay'))else {}
    for file in sorted(folder.glob('*.sdf')):
        mol=Chem.MolFromMolFile(str(file));key_bytes=pose_key(mol)
        if key_bytes in cache:value=cache[key_bytes]
        elif original is not None and pose_key(original)==key_bytes:value=dict(old)
        else:
            try:
                with TemporaryDirectory()as tmp:
                    p=Path(tmp)/'pose.sdf';mol.SetProp('_Name','');Chem.MolToMolFile(mol,str(p));pred=next(safe_supply_mols(p,**buster.config['loading']['mol_pred']))
                    rmsd=float(check_rmsd(pred,truth)['results']['rmsd']);geometry=bool(np.isfinite(rmsd)and 0<=rmsd<=2)
                    value=dict(rmsd=rmsd if np.isfinite(rmsd)else None,geometry=geometry,joint=False)
                    if geometry:
                        data=pd.DataFrame([dict(mol_pred=str(p),mol_true=str(reference),mol_cond=str(receptor))]);r=buster.bust_table(data,full_report=True).iloc[0];geometry=pd.notna(r.rmsd)and 0<=float(r.rmsd)<=2
                        value.update(rmsd=float(r.rmsd)if pd.notna(r.rmsd)else None,geometry=bool(geometry),joint=bool(geometry and all(pd.notna(r[k])and bool(r[k])for k in fields)))
            except Exception as ex:value=dict(error=repr(ex),geometry=False,joint=False)
        cache[key_bytes]=value;saved[file.stem]=value
    partial=out.with_suffix('.tmp');partial.write_text(json.dumps(saved));partial.replace(out);print(panel,key,flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get("DOCKING_EVAL_WORKERS", "1")))as pool:
        while True:
            dirs=[p.parent for p in experiment.glob('*/*/result.json')if not (p.parent/'scores.json').exists()and list(p.parent.glob('*.sdf')) and (not panels or p.parent.parent.name in panels)]
            if dirs:
                list(pool.map(run,dirs,chunksize=2))
            else:time.sleep(10)
            if (experiment/'finished').exists()and not dirs:break
