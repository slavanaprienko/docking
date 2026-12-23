"""Run Trim on the authors' aligned template receptor and query chemistry."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import hashlib,json,shutil,sys,time
from docking.refine import __main__ as cli

root=Path('build/frontier')
roster=json.loads((root/'aligndock-roster.json').read_text())
roster.sort(key=lambda r:hashlib.sha256(('aligndock-v1-'+r['key']).encode()).digest())
mode=sys.argv[1]
strength=None if mode=='baseline' else (1.6 if mode.startswith('extra') else float(mode))
def run(row):
    key=row['key']
    source=root/'inputs/aligndock'/key
    output=root/'aligndock-runs'/mode/key
    output.mkdir(exist_ok=True,parents=True)
    if (output/'result.json').exists():return key,'cached'
    t=time.perf_counter()
    status=1
    try:
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/'out'
            args=['--receptor',str(source/'protein.pdb'),'--ligand',str(source/'query.sdf'),
                  '--site',str(source/'site.sdf'),'--rosette','--threads','1','--seed','17','--out-dir',str(d)]
            if strength is not None:args+=['--site-search',str(strength)]
            if mode.startswith('extra'):args+=['--site-extra']
            if mode=='extra-early':args+=['--site-early']
            status=cli.main(args)
            if status==0:
                shutil.copyfile(d/'poses/ligand-1-poses.sdf',output/'poses.sdf')
                shutil.copyfile(d/'ranking.jsonl',output/'ranking.jsonl')
    except (Exception,SystemExit) as exc:
        (output/'error').write_text(repr(exc))
        status=1
    (output/'result.json').write_text(json.dumps({'status':status,'seconds':time.perf_counter()-t}))
    return key,status
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:
        for row in p.map(run,roster,chunksize=2):print(*row,flush=True)
