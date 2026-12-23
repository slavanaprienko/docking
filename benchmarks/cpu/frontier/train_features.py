"""Extract nonlinear pose-ranker training features from archived pre-benchmark complexes."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,json,hashlib
import numpy as np
from docking.refine import physics
from docking.refine.rigid._native import library

root=Path('build/frontier')
corpus=Path('../sol_corpus/full')
output=root/'train'
output.mkdir(exist_ok=True)

def excluded_entries():
    blocked=set()
    for name,columns in [
        ('benchmarks/cpu/astex.csv',('query','receptor')),
        ('benchmarks/cpu/subset.csv',('query','receptor')),
        ('benchmarks/tide/candidates.csv',('query','receptor')),
        ('benchmarks/results/external07/posex-overlap.csv',('receptor','reference')),
    ]:
        for row in csv.DictReader(open(name)):
            blocked.update(row[c].upper() for c in columns)
    blocked.update(key[:4].upper() for key in Path('benchmarks/datasets/posebusters-v2-ids.txt').read_text().splitlines())
    # If AlignDockBench's authoritative pair list becomes available, include those exact entries too.
    extra=root/'aligndock/exclude.txt'
    if extra.exists():blocked.update(extra.read_text().upper().splitlines())
    return blocked

def run(folder):
    dest=output/(folder.name+'.npz')
    if dest.exists():return ('cached',folder.name)
    try:
        with np.load(folder/'coordinates.npz',allow_pickle=False) as z:
            xyz=z['poses_A']
            names=tuple(z['ccd_names'])
            rmsd=np.min(z['rmsd_by_reference_A'],axis=1)
            energy=z['native_energy']
        native=library(Path('build/libdocking-rigid.dylib').resolve())
        feats=physics.encode(folder/'receptor.cif',folder/'ligand.cif',names,xyz,native=native).matrix()
        assert feats.shape==(len(xyz),890) and np.isfinite(feats).all()
        np.savez_compressed(dest,features=feats.astype(np.float32),rmsd=rmsd.astype(np.float32),energy=energy.astype(np.float32),heavy=len(names))
        return ('ok',folder.name)
    except Exception as exc:return ('failed',folder.name,repr(exc))

if __name__=='__main__':
    blocked=excluded_entries()
    eligible=[p for p in sorted(corpus.iterdir()) if (p/'coordinates.npz').exists() and p.name[:4].upper() not in blocked]
    print('excluded entries',len(blocked),'eligible complexes',len(eligible),flush=True)
    (root/'train-excluded.json').write_text(json.dumps(sorted(blocked)))
    (root/'train-roster.json').write_text(json.dumps([p.name for p in eligible]))
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(run,eligible,chunksize=4):
            print(*row,flush=True)
