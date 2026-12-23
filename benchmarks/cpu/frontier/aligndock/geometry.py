from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
from rdkit import Chem
from posebusters.modules.rmsd import robust_rmsd
root=Path('build/frontier')
def run(row):
    key=row['key']
    ref=Chem.SDMolSupplier(str(root/'answers/aligndock'/key/'truth.sdf'))[0]
    values={}
    for mode in ['baseline','1.6','shape','extra','extra-early','shape-search','shape-search-early']:
        path=root/'aligndock-runs'/mode/key/'poses.sdf'
        if not path.exists():continue
        try:
            mols=list(Chem.SDMolSupplier(str(path)))
            values[mode]=[float(robust_rmsd(ref,mol)) for mol in mols if mol is not None]
        except Exception:values[mode]=[]
    return key,values
if __name__=='__main__':
    rows=json.loads((root/'aligndock-roster.json').read_text())
    with ProcessPoolExecutor(2) as pool:
        data=dict(pool.map(run,rows,chunksize=6))
    (root/'aligndock/geometry.json').write_text(json.dumps(data))
    for mode in ['baseline','1.6','shape','extra','extra-early','shape-search','shape-search-early']:
        a=[x[mode]for x in data.values()if mode in x]
        print(mode,len(a),sum(bool(x and x[0]<=2)for x in a),sum(any(d<=2 for d in x)for x in a))
