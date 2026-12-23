"""Fit the shortlist ranker at an intermediate point in external cross-dock generation."""
import argparse,hashlib,json
from pathlib import Path

import lightgbm as lgb
import numpy as np

root=Path('build/frontier')

def train(feature,suffix):
    blocked=set(json.loads((root/'train-excluded.json').read_text()))|set((root/'aligndock/exclude.txt').read_text().splitlines())
    train=[];valid=[]
    for p in sorted((root/'quay').glob('*.npz')):
        if p.name.endswith('.tmp.npz'):continue
        assert all(key[:4]not in blocked for key in p.stem.split('__'))
        with np.load(p) as d:
            if feature not in d:continue
            row=dict(features=d[feature],rmsd=d['shortlist_rmsd'],family=str(d['family']),pair=p.stem)
        rows=valid if int(hashlib.sha256(('quay-family17'+row['family']).encode()).hexdigest()[:8],16)%5==0 else train
        rows.append(row)
    def flatten(rows):
        x=np.concatenate([r['features']for r in rows]);rmsd=np.concatenate([r['rmsd']for r in rows]);label=np.select([rmsd<=2,rmsd<=3,rmsd<=4,rmsd<=6],[4,3,2,1],default=0)
        return x,label,[len(r['rmsd'])for r in rows]
    tx,ty,tg=flatten(train);vx,vy,vg=flatten(valid)
    params=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1,3],label_gain=[0.,.12,.35,.65,1.],learning_rate=.045,
                num_leaves=23,max_depth=7,min_data_in_leaf=35,feature_fraction=.85,bagging_fraction=.85,bagging_freq=1,
                lambda_l2=3.,max_bin=63,num_threads=2,seed=17,verbosity=-1)
    a=lgb.Dataset(tx,ty,group=tg);b=lgb.Dataset(vx,vy,group=vg,reference=a)
    model=lgb.train(params,a,num_boost_round=300,valid_sets=[b],callbacks=[lgb.log_evaluation(50)])
    variants=[]
    for n in (20,40,80,120,180,240,300):
        prediction=model.predict(vx,num_iteration=n,num_threads=2)
        for penalty in (0.,.15,.3,.5,.8,1.2):
            offset=0;hits=0
            for row in valid:
                y=row['rmsd'];score=prediction[offset:offset+len(y)];offset+=len(y)
                hits+=int(y[np.argmax(score-penalty*np.log1p(np.arange(len(y))))]<=2)
            variants.append((hits,n,penalty))
    hits,n,penalty=max(variants,key=lambda r:(r[0],-r[1],r[2]))
    baseline=sum(int(r['rmsd'][0]<=2)for r in valid);oracle=sum(int(r['rmsd'].min()<=2)for r in valid)
    print(feature,'train',len(train),'validation',len(valid),'baseline',baseline,'learned',hits,'oracle',oracle,'penalty',penalty,'trees',n,flush=True)
    x,y,g=flatten(train+valid);final=lgb.train(params,lgb.Dataset(x,y,group=g),num_boost_round=n)
    final.save_model(str(root/f'quay-{feature}{suffix}.txt'))
    (root/f'quay-{feature}{suffix}.json').write_text(json.dumps(dict(training=[r['pair']for r in train],validation=[r['pair']for r in valid],penalty=penalty,rounds=n,baseline=baseline,learned=hits,oracle=oracle),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--suffix',required=True);args=parser.parse_args()
    for feature in ('shortlist','short_box'):train(feature,args.suffix)
