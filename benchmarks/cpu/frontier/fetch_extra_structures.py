"""Acquire all remaining eligible structures and CCD definitions in the local metadata inventory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,json,time,subprocess
from tempfile import NamedTemporaryFile

root=Path('build/frontier');source=Path('../bench-next')
blocked=set(json.loads((root/'train-excluded.json').read_text())) | set((root/'aligndock/exclude.txt').read_text().splitlines())
existing={p.parent.name for p in Path('../sol_corpus/full').glob('*/coordinates.npz')}

def fetch(item):
    kind,identifier=item
    if kind=='structure':
        path=source/'structures'/f'{identifier}.cif.gz';url=f'https://files.rcsb.org/download/{identifier}.cif.gz'
    else:
        path=source/'components'/f'{identifier}.cif';url=f'https://files.rcsb.org/ligands/download/{identifier}.cif'
    if path.exists():return kind,identifier,'cached'
    for attempt in range(3):
        try:
            data=subprocess.check_output(["curl","-fsSL","--max-time","45",url],stderr=subprocess.PIPE)
            if kind=='structure' and data[:2]!=b'\x1f\x8b':raise ValueError('Unexpected structure response')
            if kind=='component' and not data.lstrip().startswith(b'data_'):raise ValueError('Unexpected CCD response')
            with NamedTemporaryFile(dir=path.parent,delete=False)as handle:
                handle.write(data);temporary=Path(handle.name)
            temporary.replace(path)
            return kind,identifier,'ok',len(data)
        except Exception as error:
            if attempt==2:return kind,identifier,'failed',repr(error)
            time.sleep(2**attempt)

if __name__=='__main__':
    rows={}
    for r in csv.DictReader(open('../pdb_scope/candidates.tsv'),delimiter='\t'):
        key=r['pdb']+'_'+r['ccd']
        if r['pdb']not in blocked and key not in existing:rows[key]=r
    structures=sorted({r['pdb']for r in rows.values()});components=sorted({r['ccd']for r in rows.values()})
    jobs=[('component',c)for c in components if not (source/'components'/f'{c}.cif').exists()]
    jobs.extend(('structure',e)for e in structures if not (source/'structures'/f'{e}.cif.gz').exists())
    (root/'extra-download-roster.json').write_text(json.dumps(jobs,indent=2))
    print('Eligible candidate pairs',len(rows),'missing files',len(jobs),flush=True)
    with ThreadPoolExecutor(6)as pool:
        for result in pool.map(fetch,jobs):print(*result,flush=True)
