"""Test receptor-only pharmacophore triangle placements in the box-only pilot."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json,shutil,time
from docking.refine import __main__ as cli

root=Path('build/frontier');binary=root/'triangles-build/docking-pose-archive';native=Path('build/libdocking-rigid.dylib')

def run(row):
    panel,key=row['panel'],row['key'];source=root/'inputs'/panel/key;dest=root/'triplets'/panel/key
    dest.mkdir(parents=True,exist_ok=True);result=dest/'result.json'
    if result.exists():return panel,key,'cached'
    start=time.perf_counter();status=1
    try:
        center,size=json.loads((source/'box.json').read_text())
        with TemporaryDirectory()as tmp:
            out=Path(tmp)/'result';args=['--receptor',str(source/'protein.pdb'),'--ligand',str(source/'query.sdf'),'--center',*map(str,center),
                '--size',*map(str,size),'--threads','1','--seed','17','--pocket-triplets','--archive-binary',str(binary),'--refinement-library',str(native),'--out-dir',str(out)]
            status=cli.main(args)
            if status==0:shutil.copyfile(out/'poses/ligand-1-poses.sdf',dest/'poses.sdf')
    except(Exception,SystemExit)as ex:(dest/'error').write_text(repr(ex));status=1
    result.write_text(json.dumps(dict(status=status,seconds=time.perf_counter()-start)));return panel,key,status

if __name__=='__main__':
    rows=[r for r in json.loads((root/'pilot-roster.json').read_text())if not r['site']]
    with ProcessPoolExecutor(1)as pool:
        for row in pool.map(run,rows,chunksize=2):print(*row,flush=True)
