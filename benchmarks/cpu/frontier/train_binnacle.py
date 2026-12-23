"""Prepare atomic training features and fit a graph pose scorer on external complexes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import copy,hashlib,json,sys

import numpy as np
import torch
import torch.nn.functional as F
from docking.refine import binnacle
from docking.refine.rigid._native import library

root=Path('build/frontier');corpus=Path('../sol_corpus/full');out=root/'binnacle';out.mkdir(exist_ok=True)
blocked=set(json.loads((root/'train-excluded.json').read_text()))|set((root/'aligndock/exclude.txt').read_text().splitlines())
native_path=Path('build/libdocking-rigid.dylib').resolve()

def prepare(key):
    dest=out/(key+'.npz')
    if dest.exists():return key,'cached'
    assert key[:4]not in blocked
    try:
        directory=corpus/key
        with np.load(directory/'coordinates.npz')as z:
            xyz=z['poses_A'];names=tuple(z['ccd_names']);rmsd=z['rmsd_by_reference_A'].min(1);energy=z['native_energy']
        native=library(native_path)
        features,edges=binnacle.atom_features(directory/'receptor.cif',directory/'ligand.cif',names,xyz,native=native)
        family=json.loads((directory/'preparation.json').read_text())['accession']
        tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,features=features.astype(np.float16),edges=edges,rmsd=rmsd.astype(np.float32),energy=energy.astype(np.float32),family=family);tmp.replace(dest)
        return key,'ok',features.shape
    except Exception as e:return key,'failed',repr(e)

def batch(rows,mean,scale):
    p=max(len(r['rmsd'])for r in rows);a=max(r['features'].shape[1]for r in rows);n=len(rows)
    x=torch.zeros(n,p,a,len(mean));edges=torch.zeros(n,a,a);atom_mask=torch.zeros(n,a,dtype=torch.bool);pose_mask=torch.zeros(n,p,dtype=torch.bool);y=torch.full((n,p),1.e3);energy=torch.zeros(n,p,2)
    for i,r in enumerate(rows):
        f=torch.tensor(r['features'].astype(np.float32));nr,na=f.shape[:2];x[i,:nr,:na]=((f-mean)/scale).clamp(-8,8);edges[i,:na,:na]=torch.from_numpy(binnacle.adjacency(r['edges'],na));atom_mask[i,:na]=True;pose_mask[i,:nr]=True;y[i,:nr]=torch.from_numpy(r['rmsd']);e=torch.from_numpy(r['energy'])/na;energy[i,:nr]=torch.stack((e,(e-e.mean())/e.std(unbiased=False).clamp_min(.04)),dim=-1)
    return x,edges,atom_mask,pose_mask,y,energy

def evaluate(model,valid,mean,scale):
    model.eval();hits=Counter();mean_rmsd=Counter()
    with torch.inference_mode():
        for start in range(0,len(valid),8):
            rows=valid[start:start+8];x,edges,atoms,poses,y,e=batch(rows,mean,scale);pred=model(x,edges,atoms,e);score=(pred[...,0]+.4*pred[...,1]).masked_fill(~poses,-1.e6)
            cost=torch.log1p(torch.arange(score.shape[1]))
            for penalty in (0.,.15,.3,.5,.8,1.2):
                ranks=(score-penalty*cost).argmax(1);dist=y[torch.arange(len(rows)),ranks];hits[penalty]+=int((dist<=2).sum());mean_rmsd[penalty]+=float(dist.sum())
    penalty=max(hits,key=lambda k:(hits[k],-mean_rmsd[k]));return hits[penalty],penalty

def fit(train,valid,epochs=30):
    torch.manual_seed(17);model=binnacle.AtomPoseRanker();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.003)
    # Compute normalization over all real atoms without retaining a giant padded array.
    count=0;total=np.zeros(160,dtype=np.float64);squares=np.zeros_like(total)
    for r in train:
        x=r['features'].reshape(-1,160).astype(np.float64);count+=len(x);total+=x.sum(0);squares+=np.square(x).sum(0)
    mean=torch.tensor(total/count,dtype=torch.float32);scale=torch.tensor(np.sqrt(np.maximum(.0025,squares/count-(total/count)**2)),dtype=torch.float32)
    generator=torch.Generator().manual_seed(17);best=None
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(train),generator=generator).split(8):
            rows=[train[int(i)]for i in ids];x,edges,atoms,poses,y,e=batch(rows,mean,scale);pred=model(x,edges,atoms,e);score=(pred[...,0]+.4*pred[...,1]).masked_fill(~poses,-1.e6);near=(y<=2).float();target=torch.softmax((-y/.85+near).masked_fill(~poses,-1.e6),dim=1)
            ranking=-(target*F.log_softmax(score,dim=1)).sum(1).mean();binary=(F.binary_cross_entropy_with_logits(pred[...,1],near,reduction='none',pos_weight=torch.tensor(2.))*poses).sum()/poses.sum();regression=(F.smooth_l1_loss(pred[...,2],torch.log1p(y),reduction='none')*poses).sum()/poses.sum()
            loss=ranking+.35*binary+.2*regression;optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        hits,penalty=evaluate(model,valid,mean,scale)
        if best is None or hits>best[0]:best=(hits,penalty,epoch,copy.deepcopy(model.state_dict()))
        if epoch%3==0:print('epoch',epoch,'validation hits',hits,'best',best[:3],flush=True)
    hits,penalty,epoch,weights=best
    print('validation',len(valid),'baseline',sum(r['rmsd'][0]<=2 for r in valid),'oracle',sum(r['rmsd'].min()<=2 for r in valid),'model',hits,flush=True)
    torch.save(dict(weights=weights,mean=mean,scale=scale,penalty=penalty),root/'binnacle.pt')
    (root/'binnacle-training.json').write_text(json.dumps(dict(train=[r['key']for r in train],validation=[r['key']for r in valid],hits=hits,epoch=epoch,penalty=penalty),indent=2))

if __name__=='__main__':
    keys=[p.stem for p in sorted((root/'train').glob('*.npz'))if p.stem[:4]not in blocked]
    with ProcessPoolExecutor(2)as pool:
        for r in pool.map(prepare,keys,chunksize=3):print(*r,flush=True)
    train=[];valid=[]
    for p in sorted(out.glob('*.npz')):
        if p.name.endswith('.tmp.npz'):continue
        r=dict(np.load(p));r['key']=p.stem;family=str(r['family'])
        target=valid if int(hashlib.sha256(('quay-family17'+family).encode()).hexdigest()[:8],16)%5==0 else train
        target.append(r)
    print('training',len(train),'validation',len(valid),flush=True)
    torch.set_num_threads(2);fit(train,valid)
