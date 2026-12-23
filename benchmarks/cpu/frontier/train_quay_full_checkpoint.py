"""Fit an intermediate full-pool model while cross-dock candidate generation continues."""
import argparse,hashlib,json
from pathlib import Path
import lightgbm as lgb
import numpy as np

root=Path('build/frontier')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--suffix',required=True);args=parser.parse_args()
    blocked=set(json.loads((root/'train-excluded.json').read_text()))|set((root/'aligndock/exclude.txt').read_text().splitlines());train=[];valid=[]
    for p in sorted((root/'quay').glob('*.npz')):
        if p.name.endswith('.tmp.npz'):continue
        assert all(key[:4]not in blocked for key in p.stem.split('__'))
        with np.load(p)as d:r=dict(features=d['features'],rmsd=d['rmsd'],base=int(d['base']),family=str(d['family']),pair=p.stem)
        rows=valid if int(hashlib.sha256(('quay-family17'+r['family']).encode()).hexdigest()[:8],16)%5==0 else train;rows.append(r)
    def flatten(rows):
        x=np.concatenate([r['features']for r in rows]);y=np.concatenate([r['rmsd']for r in rows]);levels=np.select([y<=2,y<=3,y<=4,y<=6],[4,3,2,1],default=0);g=[len(r['rmsd'])for r in rows];return x,levels,g
    tx,ty,tg=flatten(train);vx,vy,vg=flatten(valid);a=lgb.Dataset(tx,ty,group=tg);b=lgb.Dataset(vx,vy,group=vg,reference=a)
    params=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1,5],label_gain=[0.,.12,.35,.65,1.],learning_rate=.055,num_leaves=31,max_depth=8,
                min_data_in_leaf=100,feature_fraction=.75,bagging_fraction=.8,bagging_freq=1,lambda_l2=3.,max_bin=63,num_threads=2,seed=17,verbosity=-1)
    model=lgb.train(params,a,num_boost_round=220,valid_sets=[b],callbacks=[lgb.log_evaluation(40)])
    options=[]
    for n in (40,80,120,160,220):
        value=model.predict(vx,num_iteration=n,num_threads=2);off=0;hits=0
        for r in valid:
            y=r['rmsd'];hits+=int(y[np.argmax(value[off:off+len(y)])]<=2);off+=len(y)
        options.append((hits,n))
    hits,n=max(options,key=lambda r:(r[0],-r[1]));baseline=sum(r['rmsd'][r['base']]<=2 for r in valid);oracle=sum(r['rmsd'].min()<=2 for r in valid)
    print('pairs',len(train),len(valid),'baseline',baseline,'oracle',oracle,'validation model',options,flush=True)
    model.save_model(str(root/f'quay-full{args.suffix}.txt'),num_iteration=n)
    (root/f'quay-full{args.suffix}.json').write_text(json.dumps(dict(training=[r['pair']for r in train],validation=[r['pair']for r in valid],baseline=int(baseline),oracle=int(oracle),hits=hits,trees=n),indent=2))
if __name__=='__main__':main()
