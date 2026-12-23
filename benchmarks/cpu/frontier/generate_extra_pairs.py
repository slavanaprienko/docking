"""Choose diverse training pairs from the expanded, independently prepared complexes."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from pathlib import Path
import hashlib,json,os

import gemmi
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph

root=Path('build/frontier');combined=root/'combined-corpus'
os.environ['DOCKING_CROSSDOCK_CORPUS']=str(combined)
from train_sextant import aligned_marker,blocked,pocket_chains

fingerprints=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
family_output=root/'expanded-pair-families';family_output.mkdir(exist_ok=True)

@lru_cache(maxsize=512)
def fp(key):
    molecule=heavy_graph(read_ccd_block(gemmi.cif.read_file(str(combined/key/'ligand.cif')).sole_block())[0])
    return fingerprints.GetFingerprint(molecule)


@lru_cache(maxsize=1024)
def pocket_signature(key):
    chains=[]
    for chain in pocket_chains(key):
        selected={k for k,v in chain.items() if v[1]}
        if len(selected)>=12:chains.append((selected,Counter(k[2]for k in selected)))
    return chains


def pocket_similarity(a,b):
    best=0.
    for aa,ac in pocket_signature(a):
        for bb,bc in pocket_signature(b):
            sequence=len(aa&bb)/max(1,min(len(aa),len(bb)))
            composition=sum((ac&bc).values())/max(1,max(len(aa),len(bb)))
            best=max(best,.8*sequence+.2*composition)
    return best


def align_pairs(item):
    family,keys=item
    fingerprint=hashlib.sha256(('\n'.join(sorted(keys))).encode()).hexdigest()
    cache=family_output/(family+'.json')
    if cache.exists():
        existing=json.loads(cache.read_text())
        if existing['fingerprint']==fingerprint:return family,existing['pairs']
    accepted=[]
    initial=json.loads((root/'sextant-training.json').read_text())
    previous=set(initial['train_pairs']+initial['validation_pairs'])
    for query in keys:
        donors=[d for d in keys if d[:4]!=query[:4] and d.split('_',1)[-1]!=query.split('_',1)[-1] and query+'__'+d not in previous]
        if not donors:continue
        try:
            qfp=fp(query)
            groups=defaultdict(list)
            for donor in donors:
                similarity=DataStructs.TanimotoSimilarity(qfp,fp(donor))
                level=2 if similarity>=.6 else 1 if similarity>=.3 else 0
                groups[level].append((donor,similarity))
            for group in groups.values():group.sort(key=lambda d:(-pocket_similarity(query,d[0]),hashlib.sha256(('quay-expanded'+query+d[0]).encode()).digest()))
            chosen=0
            for level in (2,1,0):
                for donor,similarity in groups[level][:24]:
                    if aligned_marker(donor,query) is None:continue
                    accepted.append(dict(pair=query+'__'+donor,family=family,similarity=similarity));chosen+=1;break
            if chosen<3:
                used={r['pair'] for r in accepted}
                for donor in sorted(donors,key=lambda d:(-pocket_similarity(query,d),hashlib.sha256(('quay-extra'+query+d).encode()).digest()))[:32]:
                    pair=query+'__'+donor
                    if pair in used or aligned_marker(donor,query) is None:continue
                    accepted.append(dict(pair=pair,family=family,similarity=DataStructs.TanimotoSimilarity(qfp,fp(donor))))
                    chosen+=1
                    if chosen==3:break
        except (RuntimeError,ValueError,KeyError):continue
    temp=cache.with_suffix('.tmp');temp.write_text(json.dumps(dict(fingerprint=fingerprint,pairs=accepted)));temp.replace(cache)
    return family,accepted

if __name__=='__main__':
    families=defaultdict(list)
    for path in sorted(combined.iterdir()):
        if path.name[:4]in blocked or not (path/'coordinates.npz').exists():continue
        family=json.loads((path/'preparation.json').read_text())['accession'].split('-')[0]
        families[family].append(path.name)
    rows=[]
    with ProcessPoolExecutor(int(os.environ.get("DOCKING_EXPERIMENT_WORKERS","2")))as pool:
        jobs=[pool.submit(align_pairs,(k,v))for k,v in families.items()if len(v)>1]
        for job in as_completed(jobs):
            family,pairs=job.result();rows.extend(pairs);print(family,len(pairs),len(rows),flush=True)
    (root/'expanded-training-pairs.json').write_text(json.dumps([r['pair']for r in rows],indent=2))
    (root/'expanded-training-pair-details.json').write_text(json.dumps(rows,indent=2))
    print('Pairs',len(rows),'families',len({r['family']for r in rows}),flush=True)
