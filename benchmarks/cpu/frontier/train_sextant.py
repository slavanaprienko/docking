"""Construct non-benchmark template pairs and learn context-sensitive pose scores."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib,json,sys,os

import gemmi
import lightgbm as lgb
import numpy as np
from scipy.spatial.distance import cdist
from docking.refine import sextant, rosette

root=Path('build/frontier')
corpus=Path(os.environ.get('DOCKING_CROSSDOCK_CORPUS','../sol_corpus/full'))
output=root/'sextant'
output.mkdir(exist_ok=True)
blocked=set(json.loads((root/'train-excluded.json').read_text()))
blocked.update((root/'aligndock/exclude.txt').read_text().splitlines())
groups=defaultdict(list)
for f in sorted((root/'train').glob('*.npz')):
    if f.stem[:4].upper() in blocked:continue
    info=json.loads((corpus/f.stem/'preparation.json').read_text())
    groups[info['accession']].append(f.stem)

@lru_cache(maxsize=80)
def ligand_info(key):
    with np.load(corpus/key/'coordinates.npz') as z:
        points=z['references_A'][int(z['primary_reference'])]
        elements=np.array([gemmi.Element(x).atomic_number for x in z['ccd_elements']])
    return points,elements

@lru_cache(maxsize=80)
def pocket_chains(key):
    marker,_=ligand_info(key)
    block=gemmi.cif.read_file(str(corpus/key/'receptor.cif')).sole_block()
    table=block.find('_atom_site.', ['label_atom_id','label_comp_id','auth_asym_id','auth_seq_id','pdbx_PDB_ins_code','Cartn_x','Cartn_y','Cartn_z'])
    chains=defaultdict(dict)
    for atom,res,chain,seq,icode,x,y,z in table:
        if atom!='CA':continue
        xyz=np.array([float(x),float(y),float(z)])
        local=np.min(np.linalg.norm(marker-xyz,axis=1))<14
        chains[chain][seq,icode,res]=(xyz,local)
    return list(chains.values())


def fit(source,target):
    center1,center2=source.mean(0),target.mean(0)
    u,_,v=np.linalg.svd((source-center1).T@(target-center2))
    rot=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
    return rot,center2-center1@rot


def matching_atoms(a,b,sequence=False):
    if not sequence:
        keys=sorted(a.keys() & b.keys())
        local=[k for k in keys if a[k][1] and b[k][1]]
        return [(b[k][0],a[k][0])for k in local]
    aa,bb=list(a),list(b)
    def letters(keys):
        return ''.join(gemmi.find_tabulated_residue(k[2]).one_letter_code.strip() or 'X' for k in keys)
    sa,sb=letters(aa),letters(bb)
    if not sa or not sb:return []
    aligned=gemmi.align_string_sequences(list(sa),list(sb),[])
    g1,g2=aligned.add_gaps(sa,1),aligned.add_gaps(sb,2)
    if len(g1)!=len(g2):return []
    i=j=0; result=[]
    for c,d in zip(g1,g2):
        if c!='-' and d!='-' and c==d and a[aa[i]][1] and b[bb[j]][1]:
            result.append((b[bb[j]][0],a[aa[i]][0]))
        i+=c!='-';j+=d!='-'
    return result


def aligned_marker(query,donor):
    qxyz,_=ligand_info(query)
    dxyz,dz=ligand_info(donor)
    best=None
    for sequence in (False, True):
        for a in pocket_chains(query):
            for b in pocket_chains(donor):
                pairs=matching_atoms(a,b,sequence)
                if len(pairs)<12:continue
                source,target=np.asarray(pairs).transpose(1,0,2)
                keep=np.ones(len(pairs),bool)
                for _ in range(3):
                    if keep.sum()<12:break
                    r,t=fit(source[keep],target[keep])
                    errors=np.linalg.norm(source@r+t-target,axis=1)
                    keep=errors<2.
                if keep.sum()<12:continue
                rmse=np.sqrt(np.mean(errors[keep]**2))
                if rmse>1.5:continue
                marker=dxyz@r+t
                # Both ligands must occupy the same training pocket. This is a
                # training-pair selection step using external crystal structures.
                distance=cdist(qxyz,marker)
                overlap=.5*((distance.min(0)<3).mean()+(distance.min(1)<3).mean())
                if overlap<.30:continue
                score=keep.sum()*overlap/(1+rmse)
                if best is None or score>best[0]:best=score,marker,dz
        if best is not None:break
    return None if best is None else (best[1],best[2])


def features_for_group(item):
    family,keys=item
    done=output/(family+'.npz')
    if done.exists():return family,'cached'
    values=[];labels=[];counts=[];pair_names=[];energies=[];site_scores=[]
    for query in keys:
        with np.load(corpus/query/'coordinates.npz') as z:
            poses=z['poses_A'];rmsd=z['rmsd_by_reference_A'].min(1);energy=z['native_energy']
            qz=np.array([gemmi.Element(x).atomic_number for x in z['ccd_elements']])
        if not np.isfinite(rmsd).all():continue
        with np.load(root/'train'/(query+'.npz')) as z: interactions=z['features']
        donors=[d for d in keys if d[:4]!=query[:4] and d.split('_',1)[-1]!=query.split('_',1)[-1]]
        donors.sort(key=lambda d:hashlib.sha256(('sextant17'+query+d).encode()).digest())
        accepted=0
        for donor in donors:
            mapping=aligned_marker(query,donor)
            if mapping is None:continue
            marker,dz=mapping
            x=sextant.features(poses,qz,marker,dz,energy,interactions)
            if not np.isfinite(x).all():continue
            values.append(x);labels.append(rmsd);energies.append(energy);site_scores.append(rosette.score(poses,qz,marker,dz))
            counts.append(len(poses));pair_names.append(query+'__'+donor)
            accepted+=1
            if accepted==5:break
    if not values:return family,'empty'
    np.savez_compressed(done,features=np.concatenate(values),rmsd=np.concatenate(labels),counts=np.asarray(counts),
                        pairs=np.asarray(pair_names),energy=np.concatenate(energies),site=np.concatenate(site_scores))
    return family,len(pair_names)

def train():
    train=[];valid=[]
    for path in sorted(output.glob('*.npz')):
        data=dict(np.load(path)); parts=valid if int(hashlib.sha256(('sextant-family17'+path.stem).encode()).hexdigest()[:8],16)%5==0 else train
        assert all(p.split('__')[0][:4] not in blocked and p.split('__')[1][:4] not in blocked for p in data['pairs'])
        parts.append(data)
    def combine(data):
        return {key:np.concatenate([d[key] for d in data]) for key in data[0]}
    t,v=combine(train),combine(valid)
    def training_set(d,reference=None):
        r=d['rmsd'];levels=np.select([r<=2,r<=3,r<=4,r<=6],[4,3,2,1],default=0)
        return lgb.Dataset(d['features'],levels,group=d['counts'],reference=reference)
    a=training_set(t);b=training_set(v,a)
    params=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1,5],label_gain=[0.,.12,.35,.65,1.],
                learning_rate=.045,num_leaves=31,max_depth=8,min_data_in_leaf=40,feature_fraction=.8,
                bagging_fraction=.85,bagging_freq=1,lambda_l2=3.,max_bin=63,num_threads=2,seed=17,verbosity=-1)
    model=lgb.train(params,a,num_boost_round=400,valid_sets=[b],callbacks=[lgb.log_evaluation(40)])
    def hits(scores):
        offsets=np.r_[0,np.cumsum(v['counts'])]
        return sum(v['rmsd'][i+np.argmax(scores[i:j])]<=2 for i,j in zip(offsets[:-1],offsets[1:]))
    print('train pairs',len(t['pairs']),'validation pairs',len(v['pairs']),'train families',len(train),'validation families',len(valid),flush=True)
    print('validation',hits(-v['energy']),hits(v['site']),'for energy and site',flush=True)
    choices=[40,80,120,180,260,400]
    rates=[hits(model.predict(v['features'],num_iteration=n,num_threads=2))for n in choices]
    print('validation rounds',list(zip(choices,rates)),flush=True)
    n=choices[int(np.argmax(rates))]
    all_data=combine(train+valid)
    final=lgb.train(params,training_set(all_data),num_boost_round=n)
    final.save_model(str(root/'sextant.txt'))
    (root/'sextant-training.json').write_text(json.dumps(dict(train_pairs=t['pairs'].tolist(),validation_pairs=v['pairs'].tolist(),trees=n,validation_hits=list(map(int,rates))),indent=2))

if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        for result in pool.map(features_for_group,[(k,v) for k,v in groups.items() if len(v)>1],chunksize=1):
            print(*result,flush=True)
    train()
