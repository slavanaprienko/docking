"""Learn to replace the existing first choice only when an alternative is more credible."""
import hashlib,json
from pathlib import Path
import numpy as np
import lightgbm as lgb
from docking.refine.crossbeam import pairs

root=Path('build/frontier')

def run(feature):
    blocked=set(json.loads((root/'train-excluded.json').read_text()))|set((root/'aligndock/exclude.txt').read_text().splitlines());train=[];valid=[]
    for p in sorted((root/'quay').glob('*.npz')):
        if p.name.endswith('.tmp.npz'):continue
        assert all(key[:4]not in blocked for key in p.stem.split('__'))
        with np.load(p)as d:
            if feature not in d:continue
            r=dict(x=pairs(d[feature]),near=d['shortlist_rmsd']<=2,family=str(d['family']),pair=p.stem)
        rows=valid if int(hashlib.sha256(('quay-family17'+r['family']).encode()).hexdigest()[:8],16)%5==0 else train;rows.append(r)
    def flat(rows):
        x=np.concatenate([r['x']for r in rows]);y=np.concatenate([r['near'][1:].astype(int)-int(r['near'][0])for r in rows]);return x,y
    tx,ty=flat(train);vx,vy=flat(valid)
    params=dict(learning_rate=.035,num_leaves=23,max_depth=7,min_data_in_leaf=60,feature_fraction=.75,bagging_fraction=.85,bagging_freq=1,
                lambda_l2=4.,max_bin=63,num_threads=2,seed=17,verbosity=-1)
    options=[]
    for kind in ('regression','multiclass'):
        flags=dict(params,objective=kind,metric='l2'if kind=='regression'else'multi_logloss')
        if kind=='multiclass':flags['num_class']=3
        t=ty+(kind=='multiclass');v=vy+(kind=='multiclass')
        a=lgb.Dataset(tx,t);b=lgb.Dataset(vx,v,reference=a)
        model=lgb.train(flags,a,num_boost_round=240,valid_sets=[b],callbacks=[lgb.log_evaluation(80)])
        for n in (30,60,100,160,240):
            pred=model.predict(vx,num_iteration=n,num_threads=2)
            if kind=='multiclass':pred=pred[:,2]-pred[:,0]
            for threshold in (-.1,-.05,0.,.03,.06,.1,.15,.2,.3):
                hits=0;off=0;gains=0;losses=0
                for r in valid:
                    y=r['near'];vpred=pred[off:off+len(y)-1];off+=len(y)-1
                    best=int(np.argmax(vpred));j=best+1 if vpred[best]>threshold else 0
                    hits+=int(y[j]);gains+=int(y[j] and not y[0]);losses+=int(y[0] and not y[j])
                options.append((hits,-losses,gains,kind,n,threshold))
    hits,negative_losses,gains,kind,n,threshold=max(options)
    baseline=sum(int(r['near'][0])for r in valid);oracle=sum(int(r['near'].any())for r in valid)
    print(feature,len(train),len(valid),'base',baseline,'learned',hits,'oracle',oracle,'gains',gains,'losses',-negative_losses,'model',kind,n,threshold,flush=True)
    x,y=flat(train+valid);flags=dict(params,objective=kind)
    if kind=='multiclass':flags['num_class']=3;y=y+1
    final=lgb.train(flags,lgb.Dataset(x,y),num_boost_round=n)
    final.save_model(str(root/f'crossbeam-{feature}.txt'))
    (root/f'crossbeam-{feature}.json').write_text(json.dumps(dict(kind=kind,threshold=threshold,trees=n,validation=len(valid),baseline=baseline,learned=hits,oracle=oracle,training_pairs=[r['pair']for r in train],validation_pairs=[r['pair']for r in valid]),indent=2))

if __name__=='__main__':
    for feature in ('shortlist','short_box'):run(feature)
