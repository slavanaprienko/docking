"""Evaluate all nine saved PoseX-CD poses using the pinned independent-pocket evaluator."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import json,sys,math

from rdkit import Chem
from posebusters.tools.loading import safe_load_mol,safe_supply_mols
from posebusters.modules.rmsd import check_rmsd

root=Path('build/frontier');source=Path('../trim-frontier-posex').resolve();destination=root/'posex-oracle'
destination.mkdir(exist_ok=True)
sys.path.insert(0,str(Path('../reference07').resolve()))
import align07 as a

app=None;arch=None;buster=None

def run(key):
    global app,arch,buster
    dest=destination/key;dest.mkdir(exist_ok=True);out=dest/'scores.json'
    if out.exists():return key,'cached'
    if app is None:
        app=a.pymol2.PyMOL();app.start();arch=a.ZipFile(a.ARCHIVE)
        buster=a.PoseBusters(config='redock',top_n=None,max_workers=0);buster.config['loading']['mol_true']['load_all']=True
        plan=json.loads((a.RUN/'plan.json').read_text());assert a.checksum(a.encode(buster.config))==plan['redock_config_sha256']
    folder=source/'frozen'/key;first=json.loads((folder/'raw.json').read_text());preds=root/'full-pools/posex'/key/'poses.sdf'
    values=[]
    with TemporaryDirectory()as tmp:
        tmp=Path(tmp);prefix=f'posex_set/posex_cross_docking_set/{key}/{key}_'
        files=a.load_ref(arch,dict(members=dict(reference_protein=prefix+'ref_protein.pdb',ligands=prefix+'ligands.sdf',protein=prefix+'protein.pdb')),tmp)
        files['protein'].write_bytes((folder/f'{key}_model_protein.pdb').read_bytes());files['predicted']=tmp/'predicted.sdf'
        reference=safe_load_mol(files['ligands'],**buster.config['loading']['mol_true'])
        for i,molecule in enumerate(Chem.SDMolSupplier(str(preds)),1):
            if i==1:
                values.append(dict(rank=i,rmsd=first.get('rmsd'),geometry=first.get('geometry',False),joint=first.get('joint',False),verified='published'))
                continue
            try:
                Chem.MolToMolFile(molecule,str(files['predicted']))
                a.align(app.cmd,files,tmp)
                aligned=next(safe_supply_mols(tmp/'predicted_aligned.sdf',**buster.config['loading']['mol_pred']))
                rmsd=a.finite(check_rmsd(aligned,reference)['results']['rmsd'])
                if a.success(rmsd):
                    r=a.checks(buster,files,tmp);values.append(dict(rank=i,rmsd=r['rmsd'],geometry=r['geometry'],joint=r['joint'],verified='full'))
                else:values.append(dict(rank=i,rmsd=rmsd,geometry=False,joint=False,verified='rmsd'))
            except Exception as ex:values.append(dict(rank=i,geometry=False,joint=False,error=repr(ex),verified='failed'))
    out.write_text(json.dumps(values));return key,len(values),int(any(p['joint']for p in values))

if __name__=='__main__':
    keys=json.loads((source/'roster.json').read_text());assert len(keys)==463
    with ProcessPoolExecutor(2)as pool:
        for r in pool.map(run,keys,chunksize=1):print(*r,flush=True)
    rows=[json.loads(p.read_text())for p in destination.glob('*/scores.json')]
    print('cases',len(rows),'top1',sum(r[0]['joint']for r in rows),'top9',sum(any(p['joint']for p in r)for r in rows),'geometry',sum(any(p['geometry']for p in r)for r in rows),flush=True)
