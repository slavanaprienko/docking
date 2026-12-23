"""Score completed jobs against the isolated reference tree."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import pandas as pd
from rdkit import Chem
from posebusters import PoseBusters

base, truth, release = map(Path,sys.argv[1:4])
fields = next(csv.reader(open(release/'benchmarks/independent/outcomes.csv')))[6:]
assert len(fields)==20
buster=PoseBusters(config="redock",top_n=None,max_workers=0)
buster.config["loading"]["mol_true"]["load_all"]=True
assert hashlib.sha256((json.dumps(buster.config,sort_keys=True,allow_nan=False,ensure_ascii=True,separators=(',',':'))+chr(10)).encode()).hexdigest()=='72e8ae64aab94a3d3c3ac533aca0fe93840e9837c22a599c9490b332c637c998'

def first(source,d):
    if d.name=='trim':
        return Chem.SDMolSupplier(str(d/'out/poses/ligand-1-poses.sdf'))[0]
    if d.name not in ('vina','qvina2'):
        return Chem.SDMolSupplier(str(d/'out.sdf'))[0]
    mol=Chem.MolFromMolFile(str(source/'query.sdf'))
    mapping={}
    pos={}
    for line in (d/'out.pdbqt').read_text().splitlines():
        if line.startswith('ENDMDL'):
            break
        if line.startswith('REMARK INDEX MAP'):
            t=list(map(int,line.split()[3:]))
            mapping.update(zip(t[::2],t[1::2]))
        if line.startswith(('ATOM','HETATM')):
            pos[int(line[6:11])]=[float(line[i:i+8]) for i in (30,38,46)]
    assert len(set(mapping.values()))==len(mapping)
    for i in range(mol.GetNumAtoms()):
        mol.GetConformer().SetAtomPosition(i,pos[mapping[i+1]])
    return mol

for file in sorted((base/'runs').glob('*/*/result.json')):
    d=file.parent
    k=d.parent.name
    dest=d/'score.json'
    if dest.exists():
        continue
    source=base/'inputs'/k
    if json.loads(file.read_text())['status']:
        dest.write_text(json.dumps(dict(joint=False,geometry=False,error='engine')))
        continue
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'pred.sdf'
        try:
            mol=first(source,d)
            mol.SetProp('_Name','')
            Chem.MolToMolFile(mol,str(path))
            record=dict(mol_pred=str(path),mol_true=str(truth/k/'truth.sdf'),mol_cond=str(source/'protein.pdb'))
            row=buster.bust_table(pd.DataFrame([record]),full_report=True).iloc[0]
            flags={f:bool(pd.notna(row[f]) and row[f]) for f in fields}
            rmsd=float(row.rmsd) if pd.notna(row.rmsd) else None
            geo=rmsd is not None and 0<=rmsd<=2
            out=dict(rmsd=rmsd,geometry=geo,joint=geo and all(flags.values()),flags=flags)
            dest.write_text(json.dumps(out))
            print(k,d.name,rmsd,out['joint'],flush=True)
        except Exception as exc:
            print(k,d.name,repr(exc),file=sys.stderr)
