"""Score all frozen alternative winners without making their labels available to inference."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile,json,time,sys
import numpy as np
import pandas as pd
from rdkit import Chem
from posebusters import PoseBusters
from posebusters.modules.rmsd import robust_rmsd

root=Path('build/frontier')
fields=['mol_pred_loaded','mol_true_loaded','mol_cond_loaded','sanitization','molecular_formula','molecular_bonds','tetrahedral_chirality','double_bond_stereochemistry','bond_lengths','bond_angles','internal_steric_clash','aromatic_ring_flatness','double_bond_flatness','internal_energy','minimum_distance_to_protein','minimum_distance_to_organic_cofactors','minimum_distance_to_inorganic_cofactors','volume_overlap_with_protein','volume_overlap_with_organic_cofactors','volume_overlap_with_inorganic_cofactors']
_variants=['base','sextant-0.8','sextant-1.6','sextant-3.2','sextant-replace']
buster=None
def run(row):
    global buster
    if buster is None:
        buster=PoseBusters(config='redock',top_n=None,max_workers=0)
        buster.config['loading']['mol_true']['load_all']=True
    panel,key=row['panel'],row['key']
    d=root/'sextant-pilot'/panel/key
    target=d/'scores.json'
    if target.exists():return
    if not (d/'finished').exists():return
    released=root/'released'/panel/key
    base=json.loads((released/'score.json').read_text())
    reference=root/'answers'/panel/key/'truth.sdf'
    receptor=root/'inputs'/panel/key/'protein.pdb'
    ref=Chem.SDMolSupplier(str(reference))[0]
    old=Chem.SDMolSupplier(str(released/'poses.sdf'))[0]
    results={}
    cache={}
    for name in _variants:
        file=d/(name+'.sdf')
        mol=Chem.MolFromMolFile(str(file))
        coord=mol.GetConformer().GetPositions()
        # The same coordinate record and ligand graph get exactly the same score.
        h=coord.tobytes()
        if h in cache:
            results[name]=cache[h];continue
        if np.array_equal(old.GetConformer().GetPositions(),coord) and Chem.MolToSmiles(mol)==Chem.MolToSmiles(old):
            value=dict(rmsd=base.get('rmsd'),joint=base['joint'],geometry=base['geometry'])
        else:
            try:
                rmsd=float(robust_rmsd(ref,mol))
                if not np.isfinite(rmsd):raise ValueError('unavailable RMSD')
                if rmsd>2:
                    value=dict(rmsd=rmsd,joint=False,geometry=False)
                else:
                    data=pd.DataFrame([dict(mol_pred=str(file),mol_true=str(reference),mol_cond=str(receptor))])
                    r=buster.bust_table(data,full_report=True).iloc[0]
                    g=pd.notna(r.rmsd) and 0<=float(r.rmsd)<=2
                    value=dict(rmsd=float(r.rmsd),geometry=bool(g),joint=bool(g and all(pd.notna(r[k]) and bool(r[k]) for k in fields)))
            except Exception as exc:value=dict(error=repr(exc),joint=False,geometry=False)
        cache[h]=value
        results[name]=value
    target.write_text(json.dumps(results))
    print(panel,key,flush=True)
if __name__=='__main__':
    roster=json.loads((root/'pilot-roster.json').read_text())
    with ProcessPoolExecutor(1) as pool:list(pool.map(run,roster,chunksize=3))
