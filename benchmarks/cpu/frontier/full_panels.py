"""Run guided search or box-only learned ranking on the frozen full panels."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import hashlib,json,shutil,sys,time,os
import numpy as np
from docking.refine import __main__ as cli

root=Path('build/frontier')
posex_root=Path('../trim-frontier-posex')
original=cli.predict

def capture(binary,receptor,ligand,center,size,**options):
    pool=original(binary,receptor,ligand,center,size,**options)
    shutil.copyfile(receptor,destination/'receptor.cif')
    shutil.copyfile(ligand,destination/'ligand.cif')
    np.savez_compressed(destination/'pool.npz',**pool)
    return pool
cli.predict=capture

def run(row):
    global destination
    panel,key=row['panel'],row['key']
    destination=root/'full-pools'/panel/key
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'result.json').exists():return panel,key,'cached'
    if panel=='posex':
        source=Path('../harbor/cases')/key[:4]/key[:4]
        protein=source/(key[:4]+'_protein_processed.pdb')
        site=source/(key[:4]+'_ligand.sdf')
        query=Path('../harbor/starts')/(key+'.sdf')
    else:
        source=root/'inputs'/panel/key
        protein,site,query=[source/n for n in ('protein.pdb','site.sdf','query.sdf')]
    args=['--receptor',str(protein),'--ligand',str(query),'--threads','1','--seed','17','--search-budget','full']
    if row['site']:
        args+=['--site',str(site),'--rosette','--site-search','1.6','--site-extra']
    else:
        center,size=json.loads((source/'box.json').read_text())
        args+=['--center',*map(str,center),'--size',*map(str,size)]
        if panel!='astex':args+=['--meridian-model',str(root/'meridian.txt')]
    start=time.perf_counter();status=1
    try:
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'result'
            status=cli.main([*args,'--out-dir',str(out)])
            if status==0:
                shutil.copyfile(out/'poses/ligand-1-poses.sdf',destination/'poses.sdf')
                shutil.copyfile(out/'ranking.jsonl',destination/'ranking.jsonl')
                if panel=='posex':
                    f=posex_root/'frozen'/key;f.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(protein,f/(key+'_model_protein.pdb'))
                    from rdkit import Chem
                    mol=Chem.SDMolSupplier(str(destination/'poses.sdf'))[0]
                    Chem.MolToMolFile(mol,str(f/(key+'_model_ligand.sdf')))
                    (f/'winner').write_text('0')
    except (Exception,SystemExit) as exc:
        (destination/'error').write_text(repr(exc));status=1
    if panel=='posex' and status:
        f=posex_root/'frozen'/key;f.mkdir(parents=True,exist_ok=True);(f/'outcome').write_text('dock_failed')
    (destination/'result.json').write_text(json.dumps(dict(status=status,seconds=time.perf_counter()-start)))
    return panel,key,status

if __name__=='__main__':
    panels=set(sys.argv[1:])
    roster=[row for row in json.loads((root/'roster.json').read_text()) if row['panel'] in panels]
    if 'posex' in panels:
        keys=json.loads(Path('../harbor/roster.json').read_text())
        posex_root.mkdir(exist_ok=True)
        (posex_root/'roster.json').write_text(json.dumps(keys))
        roster.extend(dict(panel='posex',key=key,site=1) for key in keys)
    roster.sort(key=lambda r:hashlib.sha256(('frontier-full-v1-'+r['panel']+r['key']).encode()).digest())
    print('attempts',len(roster),flush=True)
    with ProcessPoolExecutor(int(os.environ.get("DOCKING_EXPERIMENT_WORKERS", "3"))) as pool:
        for row in pool.map(run,roster,chunksize=2):print(*row,flush=True)
    if 'posex' in panels:(posex_root/'finished').touch()
