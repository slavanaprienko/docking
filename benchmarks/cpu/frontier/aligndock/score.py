"""Score complete AlignDockBench attempt sets in the template receptor frame."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys,statistics
import numpy as np
import pandas as pd
from rdkit import Chem
from posebusters import PoseBusters
from posebusters.modules.rmsd import robust_rmsd
import csv,tempfile

root=Path('build/frontier')
variant=sys.argv[1]
buster=None
fields=next(csv.reader(open('benchmarks/independent/outcomes.csv')))[6:]
def run(row):
    global buster
    k=row['key']
    folder=root/'aligndock-runs'/variant/k
    output=folder/'score.json'
    if output.exists():
        cached=json.loads(output.read_text())
        if variant != "release013" or not cached.get("geometry") or "pb_rmsd" in cached:return cached
    outcome=json.loads((folder/'result.json').read_text())
    if outcome['status']:
        result=dict(key=k,geometry=False,joint=False,**outcome)
    else:
        if buster is None:
            buster=PoseBusters(config='redock',top_n=None,max_workers=0)
            buster.config['loading']['mol_true']['load_all']=True
        pred=Chem.SDMolSupplier(str(folder/'poses.sdf'))[0]
        ref=root/'answers/aligndock'/k/'truth.sdf'
        receptor=root/'inputs/aligndock'/k/'protein.pdb'
        truth=Chem.SDMolSupplier(str(ref))[0]
        try:
            r=float(robust_rmsd(truth,pred))
            geo=bool(np.isfinite(r) and 0<=r<=2)
            result=dict(key=k,rmsd=r if np.isfinite(r) else None,geometry=geo,joint=False,**outcome)
            if geo:
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/'pose.sdf'
                    Chem.MolToMolFile(pred,str(path))
                    data=pd.DataFrame([dict(mol_pred=str(path),mol_true=str(ref),mol_cond=str(receptor))])
                    a=buster.bust_table(data,full_report=True).iloc[0]
                    result['pb_rmsd']=float(a.rmsd) if pd.notna(a.rmsd) else None
                    result['joint']=bool(pd.notna(a.rmsd) and 0<=a.rmsd<=2 and all(pd.notna(a[f]) and bool(a[f])for f in fields))
                    result['flags']={f:bool(pd.notna(a[f]) and a[f])for f in fields}
        except Exception as exc:
            result=dict(key=k,geometry=False,joint=False,error=repr(exc),**outcome)
    output.write_text(json.dumps(result))
    return result
if __name__=='__main__':
    rows=json.loads((root/'aligndock-roster.json').read_text())
    rows=[r for r in rows if (root/'aligndock-runs'/variant/r['key']/'result.json').exists()]
    with ProcessPoolExecutor(2) as pool:
        data=list(pool.map(run,rows,chunksize=3))
    print(variant,len(data),'geometry',sum(r['geometry']for r in data),'joint',sum(r['joint']for r in data),'seconds',statistics.mean(r['seconds']for r in data))
