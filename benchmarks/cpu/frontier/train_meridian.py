"""Train a listwise ranker on archived training complexes, excluding all evaluation entries."""
from pathlib import Path
import json,hashlib
import numpy as np
import lightgbm as lgb
from docking.refine.meridian import features

root=Path('build/frontier')
blocked=set(json.loads((root/'train-excluded.json').read_text()))
blocked.update((root/'aligndock/exclude.txt').read_text().splitlines())
groups=[]
for path in sorted((root/'train').glob('*.npz')):
    if path.stem[:4].upper() in blocked:continue
    with np.load(path) as row:
        f=features(row['features'], row['energy'], int(row['heavy']))
        y=row['rmsd']
        if not np.isfinite(y).all():continue
        e=row['energy']
    meta=json.loads((Path('../sol_corpus/full')/path.stem/'preparation.json').read_text())
    family=meta['accession']
    validation=int(hashlib.sha256(('meridian-family17'+family).encode()).hexdigest()[:8],16)%5==0
    groups.append(dict(key=path.stem,features=f,rmsd=y,energy=e,family=family,validation=validation))
assert all(r['key'][:4].upper() not in blocked for r in groups)
print('eligible complexes',len(groups),'target families',len({r['family']for r in groups}),flush=True)

# Relevance rewards near-native configurations and gives progressively less credit to distant poses.
def flatten(rows):
    x=np.concatenate([r['features'] for r in rows])
    y=np.concatenate([np.select([r['rmsd']<=2,r['rmsd']<=3,r['rmsd']<=4,r['rmsd']<=6],[4,3,2,1],default=0)for r in rows])
    return x,y,[len(r['rmsd']) for r in rows]

train=[r for r in groups if not r['validation']]
valid=[r for r in groups if r['validation']]
xt,yt,nt=flatten(train)
xv,yv,nv=flatten(valid)
print('train',len(train),len(yt),'validation',len(valid),len(yv),'validation oracle',sum(np.min(r['rmsd'])<=2 for r in valid),flush=True)
params=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1,5],
            label_gain=[0,.12,.35,.65,1.],learning_rate=.055,num_leaves=23,max_depth=7,
            min_data_in_leaf=40,feature_fraction=.55,bagging_fraction=.85,bagging_freq=1,
            lambda_l2=2.,max_bin=63,num_threads=2,seed=17,verbosity=-1)
dataset=lgb.Dataset(xt,yt,group=nt)
validation=lgb.Dataset(xv,yv,group=nv,reference=dataset)
model=lgb.train(params,dataset,num_boost_round=260,valid_sets=[validation],callbacks=[lgb.log_evaluation(20)])
for n in [40,80,120,180,260]:
    prediction=model.predict(xv,num_iteration=n,num_threads=2)
    offset=0;hits=0
    for r in valid:
        s=prediction[offset:offset+len(r['rmsd'])]
        hits+=int(r['rmsd'][np.argmax(s)]<=2)
        offset+=len(s)
    print('validation rounds',n,'top1',hits,'/',len(valid),flush=True)
print('energy',sum(r['rmsd'][np.argmin(r['energy'])]<=2 for r in valid),'/',len(valid),flush=True)
model.save_model(str(root/'meridian-validation.txt'))
model2=lgb.train(params,lgb.Dataset(*flatten(groups)[:2],group=flatten(groups)[2]),num_boost_round=180)
model2.save_model(str(root/'meridian.txt'))
(root/'meridian-training.json').write_text(json.dumps({'blocked_entries':sorted(blocked),'training_entries':[r['key']for r in groups],'families':sorted({r['family']for r in groups}),'params':params,'trees':180},indent=2))
print('final training model',flush=True)
