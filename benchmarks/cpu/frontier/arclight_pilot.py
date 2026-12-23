"""Test additional independently embedded query conformations on the box-only pilot."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import hashlib,json,shutil,time
from docking.refine import __main__ as cli, arclight

root=Path('build/frontier');original=cli.predict

def add(binary,receptor,ligand,center,size,**options):
    global conformers
    conformers=arclight.add_conformers(ligand,seed=17)
    return original(binary,receptor,ligand,center,size,**options)
cli.predict=add

def run(row):
    global conformers
    panel,key=row['panel'],row['key']; source=root/'inputs'/panel/key; output=root/'arclight'/panel/key
    output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists():return panel,key,'cached'
    conformers=0;start=time.perf_counter();status=1
    center,size=json.loads((source/'box.json').read_text())
    try:
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'result'
            args=['--receptor',str(source/'protein.pdb'),'--ligand',str(source/'query.sdf'),'--center',*map(str,center),
                  '--size',*map(str,size),'--threads','1','--seed','17','--meridian-model',str(root/'meridian.txt'),'--out-dir',str(out)]
            status=cli.main(args)
            if status==0:shutil.copyfile(out/'poses/ligand-1-poses.sdf',output/'poses.sdf')
    except (Exception,SystemExit) as exc:
        (output/'error').write_text(repr(exc));status=1
    (output/'result.json').write_text(json.dumps(dict(status=status,seconds=time.perf_counter()-start,conformers=conformers)))
    return panel,key,status,conformers
if __name__=='__main__':
    rows=[r for r in json.loads((root/'pilot-roster.json').read_text()) if not r['site']]
    with ProcessPoolExecutor(2) as pool:
        for row in pool.map(run,rows,chunksize=2):print(*row,flush=True)
