"""Train a shortlist attention model on external genuine cross-docks only."""
import argparse
from pathlib import Path
import hashlib,json,copy
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from docking.refine.mainsail import PoseSelector

root=Path('build/frontier')

def load_rows(feature):
    blocked=set(json.loads((root/'train-excluded.json').read_text())) | set((root/'aligndock/exclude.txt').read_text().splitlines())
    train=[];validation=[]
    for path in sorted((root/'quay').glob('*.npz')):
        if path.name.endswith('.tmp.npz'):
            continue
        assert all(key[:4] not in blocked for key in path.stem.split('__'))
        with np.load(path) as record:
            if feature not in record:continue
            family=str(record['family']);x=record[feature];y=record['shortlist_rmsd']
        if x.shape[0]!=9 or not np.isfinite(x).all() or not np.isfinite(y).all():continue
        rows=validation if int(hashlib.sha256(('quay-family17'+family).encode()).hexdigest()[:8],16)%5==0 else train
        rows.append((x,y,family,path.stem))
    return train,validation

def matrix(rows):
    x=torch.from_numpy(np.stack([r[0]for r in rows])).float();y=torch.from_numpy(np.stack([r[1]for r in rows])).float()
    count=Counter(r[2]for r in rows);weight=torch.tensor([1/count[r[2]]**.5 for r in rows]);weight/=weight.mean()
    return x,y,weight

def score(output):
    return output[...,0]+.4*output[...,1]

def evaluate(model,x,y):
    model.eval()
    with torch.inference_mode():
        value=score(model(x));prior=torch.log1p(torch.arange(x.shape[1]))
        options=[]
        for penalty in (0.,.15,.3,.5,.8,1.2):
            rank=(value-penalty*prior).argmax(1);r=y[torch.arange(len(y)),rank]
            options.append((int((r<=2).sum()),penalty,float(r.mean())))
    return max(options,key=lambda v:(v[0],-v[2]))

def loop(model,x,y,weight,epochs,validation=None):
    optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.003)
    generator=torch.Generator().manual_seed(17)
    best=None
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(x),generator=generator).split(64):
            prediction=model(x[ids]);dist=y[ids];near=(dist<=2).float()
            targets=torch.softmax(-dist/.85+near*1.0,dim=1)
            ranking=-(targets*F.log_softmax(score(prediction),dim=1)).sum(1)
            binary=F.binary_cross_entropy_with_logits(prediction[...,1],near,reduction='none',pos_weight=torch.tensor(2.)).mean(1)
            regression=F.smooth_l1_loss(prediction[...,2],torch.log1p(dist),reduction='none').mean(1)
            loss=((ranking+.35*binary+.2*regression)*weight[ids]).mean()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if validation is not None:
            hits,penalty,mean=evaluate(model,*validation)
            if best is None or (hits,-mean)>(best[0],-best[3]):
                best=(hits,penalty,epoch,mean,copy.deepcopy(model.state_dict()))
            if epoch%10==0:print('epoch',epoch,'hits',hits,'penalty',penalty,'best',best[:4],flush=True)
    return best

def train(feature,suffix,epochs):
    train_rows,valid_rows=load_rows(feature)
    if len(train_rows)<50 or len(valid_rows)<20:raise ValueError('Insufficient independent training and validation shortlists')
    x,y,w=matrix(train_rows);vx,vy,_=matrix(valid_rows)
    mean=x.mean((0,1));scale=x.std((0,1)).clamp_min(.05)
    norm=lambda a:((a-mean)/scale).clamp(-8,8)
    model=PoseSelector(x.shape[-1]);best=loop(model,norm(x),y,w,epochs,(norm(vx),vy))
    hits,penalty,best_epoch,avg,_=best
    baseline=int((vy[:,0]<=2).sum());oracle=int((vy.min(1).values<=2).sum())
    print(feature,'train',len(x),'validation',len(vx),'baseline',baseline,'learned',hits,'oracle',oracle,flush=True)
    xa,ya,wa=matrix(train_rows+valid_rows);mean=xa.mean((0,1));scale=xa.std((0,1)).clamp_min(.05)
    torch.manual_seed(17);model=PoseSelector(xa.shape[-1]);loop(model,((xa-mean)/scale).clamp(-8,8),ya,wa,best_epoch)
    torch.save(dict(weights=model.state_dict(),mean=mean,scale=scale,rank_penalty=penalty),root/f'mainsail-{feature}{suffix}.pt')
    (root/f'mainsail-{feature}{suffix}.json').write_text(json.dumps(dict(training=[r[3]for r in train_rows],validation=[r[3]for r in valid_rows],
        validation_cases=len(vx),baseline=baseline,learned=hits,oracle=oracle,epochs=best_epoch,penalty=penalty),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--suffix',default='');parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args();torch.set_num_threads(2);torch.manual_seed(17)
    for feature in ('shortlist','short_box'):train(feature,args.suffix,args.epochs)
