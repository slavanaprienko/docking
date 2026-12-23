"""Create genuine cross-docks on external templates and fit the candidate ranker."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory,NamedTemporaryFile
import hashlib,json,sys,os,gc,shutil

import gemmi
import lightgbm as lgb
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.ligand_preparation import write_ccd
from benchmarks.run import read_ccd_block
from benchmarks.pose_ranking.archive import predict
from docking.inputs import heavy_graph
from docking.refine import precision as P, rosette, quay
from train_sextant import aligned_marker, ligand_info, root, corpus, blocked

output=root/'quay';output.mkdir(exist_ok=True)
ligand_cache=root/'quay-ligands';ligand_cache.mkdir(exist_ok=True)
budget=os.environ.get('DOCKING_CROSSDOCK_BUDGET','full')
collect_atoms=os.environ.get('DOCKING_CROSSDOCK_ATOMS')=='1'
training_threads=int(os.environ.get('DOCKING_TRAIN_THREADS','3'))
model_path=Path('benchmarks/weights/refinement').resolve();native_path=Path('build/libdocking-rigid.dylib').resolve()
binary=Path('build/docking-pose-archive').resolve();ranker=Path('benchmarks/weights/pose-pool.fdpose').resolve()

def independent_ligand(query, original):
    ligand=ligand_cache/(query+'.cif')
    if ligand.exists():
        return ligand
    mol=Chem.AddHs(original);mol.RemoveAllConformers()
    params=AllChem.ETKDGv3();params.randomSeed=17;params.numThreads=1;params.maxIterations=250
    if AllChem.EmbedMolecule(mol,params):
        params.useRandomCoords=True
        if AllChem.EmbedMolecule(mol,params):return None
    if AllChem.MMFFHasAllMoleculeParams(mol):AllChem.MMFFOptimizeMolecule(mol,maxIters=200)
    with TemporaryDirectory()as tmp:
        prepared=write_ccd(mol,Path(tmp),1)
        with NamedTemporaryFile(dir=ligand_cache,delete=False)as f:
            f.write(prepared.read_bytes());temporary=Path(f.name)
        temporary.replace(ligand)
    return ligand

def run(pair):
    query,donor=pair.split('__');dest=output/(pair+'.npz')
    if dest.exists():
        with np.load(dest) as data:
            if 'shortlist' in data:return pair,'cached'
    assert query[:4] not in blocked and donor[:4] not in blocked
    try:
        target=aligned_marker(donor,query)
        if target is None:return pair,'unaligned'
        reference,ref_elements=target;marker,marker_elements=ligand_info(donor)
        original=heavy_graph(read_ccd_block(gemmi.cif.read_file(str(corpus/query/'ligand.cif')).sole_block())[0])
        with np.load(corpus/query/'coordinates.npz') as z:ref_names=list(z['ccd_names'])
        lookup={name:i for i,name in enumerate(ref_names)}
        ids=[lookup[a.GetProp('ccd_name')] for a in original.GetAtoms()]
        reference=reference[ids];elements=np.array([a.GetAtomicNum()for a in original.GetAtoms()])
        assert np.array_equal(elements,ref_elements[ids])
        ligand=independent_ligand(query,original)
        if ligand is None:return pair,'embedding'
        receptor=corpus/donor/'receptor.cif'
        low,high=marker.min(0),marker.max(0);center=(low+high)/2;size=np.maximum(20,high-low+8)
        with TemporaryDirectory() as tmp:
            directory=Path(tmp)
            field=directory/'marker.txt';field.write_text('\n'.join(' '.join(map(str,[*xyz,int(z)]))for xyz,z in zip(marker,marker_elements))+'\n')
            pool=predict(binary,receptor,ligand,center,size,seed=17,ranker=ranker,site_field=field,site_strength=1.6,site_extra=True,budget=budget)
            x,e,ev,pr,names,base,ranked=P.validate(pool)
            expected=[f"{a.GetSymbol().upper()}{i+1}" for i,a in enumerate(original.GetAtoms())]
            assert tuple(names)==tuple(expected)
            if min(len(base),len(ranked))<24:return pair,'small'
            native=P.library(native_path);ids=P.candidates(ev,pr);xyz=x[ids];energy=e[ids]
            mat=P.physics.encode(receptor,ligand,tuple(names),xyz,native=native).matrix().astype(np.float16).astype(float)
            atom=P.choice.shift(receptor,ligand,pool,ids,model_path/'choice',None,native=native,threads=1)
            linear=.45*P._scaled((mat*np.sqrt(25./len(names)))@P.coefficients(model_path))
            site=rosette.Rosette(marker,marker_elements).adjustment(xyz,elements)
            features=quay.features(xyz,elements,marker,marker_elements,energy,mat,ev[ids],pr[ids],atom,linear,site)
            # All reference coordinates are confined to training labels, after
            # the independent dock and its features have been computed.
            matches=original.GetSubstructMatches(original,uniquify=False,useChirality=True,maxMatches=128)
            rmsd=np.full(len(xyz),np.inf)
            for match in matches:
                d=xyz-reference[np.asarray(match)]
                rmsd=np.minimum(rmsd,np.sqrt(np.square(d).sum(2).mean(1)))
            corrected=atom+linear+site
            selecting=P.cover(native,xyz,(ev[ids]+corrected)[None],(pr[ids]+corrected)[None])[0]
            assert np.isfinite(rmsd).all() and np.isfinite(features).all()
            family=json.loads((corpus/query/'preparation.json').read_text())['accession']
            final_indices = ids[selecting]
            changed, movement = P._shift(receptor, ligand, names, x, final_indices, final_indices,
                                         model_path, native_path, None)
            selected = selecting[:9]
            final_mat = P.physics.encode(receptor, ligand, tuple(names), changed, native=native).matrix()
            shortlist = quay.shortlist_features(changed, elements, energy[selected], final_mat,
                                                atom[selected], movement['rmsd'], marker, marker_elements)
            short_box = quay.shortlist_features(changed, elements, energy[selected], final_mat,
                                                atom[selected], movement['rmsd'])
            shortlist_rmsd = np.full(len(changed), np.inf)
            for match in matches:
                delta = changed - reference[np.asarray(match)]
                shortlist_rmsd = np.minimum(shortlist_rmsd, np.sqrt(np.square(delta).sum(2).mean(1)))
            extra={}
            if collect_atoms:
                from docking.refine.choice import _native
                from docking.refine.choice._environment import AtomEnvironment
                environment=AtomEnvironment.from_files(receptor,ligand)
                local=_native.transform(_native.kernels(native),environment,changed,tuple(names),1)
                extra=dict(atom_environment=local.astype(np.float16),edges=environment.ligand.edges,
                           shortlist_energy=energy[selected].astype(np.float32),shortlist_xyz=changed.astype(np.float32),
                           archive_xyz=xyz.astype(np.float32),ccd_names=np.asarray(names))
            partial = dest.with_suffix('.tmp.npz')
            np.savez_compressed(partial,features=features,rmsd=rmsd.astype(np.float32),base=int(selecting[0]),family=family,
                                shortlist=shortlist,short_box=short_box,shortlist_rmsd=shortlist_rmsd.astype(np.float32),budget=budget,**extra)
            partial.replace(dest)
            return pair,'ok',len(xyz),int(rmsd.min()<=2),int(rmsd[selecting[0]]<=2)
    except Exception as error:return pair,'failed',repr(error)

def train():
    train=[];valid=[]
    for p in sorted(output.glob('*.npz')):
        if p.name.endswith('.tmp.npz'):
            continue
        with np.load(p) as archive:
            fields=('features','rmsd','base','family','shortlist','short_box','shortlist_rmsd')
            row={field:archive[field] for field in fields if field in archive}
        family=str(row['family']).split('-')[0]
        row['pair']=p.stem;assert all(x[:4] not in blocked for x in p.stem.split('__'))
        rows=valid if int(hashlib.sha256(('quay-family17'+family).encode()).hexdigest()[:8],16)%5==0 else train
        rows.append(row)
    def flatten(rows):
        x=np.concatenate([r['features']for r in rows]);rmsd=np.concatenate([r['rmsd']for r in rows])
        labels=np.select([rmsd<=2,rmsd<=3,rmsd<=4,rmsd<=6],[4,3,2,1],default=0)
        return x,labels,[len(r['rmsd'])for r in rows]
    xt,yt,nt=flatten(train);xv,yv,nv=flatten(valid)
    a=lgb.Dataset(xt,yt,group=nt);b=lgb.Dataset(xv,yv,group=nv,reference=a)
    params=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1,5],label_gain=[0.,.12,.35,.65,1.],learning_rate=.045,
                num_leaves=31,max_depth=8,min_data_in_leaf=100,feature_fraction=.8,bagging_fraction=.85,bagging_freq=1,
                lambda_l2=3.,max_bin=63,num_threads=training_threads,seed=17,verbosity=-1)
    model=lgb.train(params,a,num_boost_round=300,valid_sets=[b],callbacks=[lgb.log_evaluation(30)])
    print('training and validation pairs',len(train),len(valid),'validation oracle',sum(r['rmsd'].min()<=2 for r in valid),
          'baseline',sum(r['rmsd'][int(r['base'])]<=2 for r in valid),flush=True)
    options=(60,120,180,240,300);rates=[]
    for n in options:
        pred=model.predict(xv,num_iteration=n,num_threads=2);count=0;offset=0
        for r in valid:
            length=len(r['rmsd']);count+=int(r['rmsd'][np.argmax(pred[offset:offset+length])]<=2);offset+=length
        rates.append(count)
    print('validation top1',list(zip(options,rates)),flush=True)
    n=options[int(np.argmax(rates))]
    del xt,yt,nt,xv,yv,nv,a,b,model
    gc.collect()
    x,y,g=flatten(train+valid)
    final=lgb.train(params,lgb.Dataset(x,y,group=g),num_boost_round=n)
    final.save_model(str(root/'quay.txt'))
    del x,y,g,final
    gc.collect()
    (root/'quay-training.json').write_text(json.dumps(dict(training=[r['pair']for r in train],validation=[r['pair']for r in valid],trees=n,hits=rates),indent=2))
    for feature in ('shortlist','short_box'):
        def flatten_short(rows):
            rows=[r for r in rows if feature in r]
            x=np.concatenate([r[feature]for r in rows]);rmsd=np.concatenate([r['shortlist_rmsd']for r in rows])
            label=np.select([rmsd<=2,rmsd<=3,rmsd<=4,rmsd<=6],[4,3,2,1],default=0)
            return x,label,[len(r['shortlist_rmsd'])for r in rows],rows
        tx,ty,tg,tr=flatten_short(train);vx,vy,vg,vr=flatten_short(valid)
        ta=lgb.Dataset(tx,ty,group=tg);vb=lgb.Dataset(vx,vy,group=vg,reference=ta)
        fitted=lgb.train(params,ta,num_boost_round=240,valid_sets=[vb],callbacks=[lgb.log_evaluation(40)])
        choices=[]
        for rounds in (40,80,120,180,240):
            scores=fitted.predict(vx,num_iteration=rounds,num_threads=2)
            for penalty in (0.,.2,.4,.7,1.):
                offset=0;hits=0
                for row in vr:
                    y=row['shortlist_rmsd'];score=scores[offset:offset+len(y)];offset+=len(y)
                    hits+=int(y[np.argmax(score-penalty*np.log1p(np.arange(len(y))))]<=2)
                choices.append((hits,rounds,penalty))
        hits,rounds,penalty=max(choices)
        baseline=sum(r['shortlist_rmsd'][0]<=2 for r in vr);oracle=sum(r['shortlist_rmsd'].min()<=2 for r in vr)
        print(feature,'validation',len(vr),'baseline',baseline,'learned',hits,'oracle',oracle,'penalty',penalty,flush=True)
        sx,sy,sg,_=flatten_short(train+valid)
        final_short=lgb.train(params,lgb.Dataset(sx,sy,group=sg),num_boost_round=rounds)
        final_short.save_model(str(root/f'quay-{feature}.txt'))
        (root/f'quay-{feature}.json').write_text(json.dumps(dict(penalty=penalty,rounds=rounds,validation_cases=len(vr),baseline=int(baseline),learned=hits,oracle=int(oracle)),indent=2))

if __name__=='__main__':
    additional=os.environ.get('DOCKING_CROSSDOCK_PAIR_MANIFEST')
    if additional:
        pairs=json.loads(Path(additional).read_text())
    else:
        manifest=json.loads((root/'sextant-training.json').read_text());pairs=manifest['train_pairs']+manifest['validation_pairs']
    # Sample only for a first runtime test if a limit is given. The full run
    # uses every aligned pair, including those without a near-native candidate.
    pairs.sort(key=lambda p:hashlib.sha256(('quay-v1-'+p).encode()).digest())
    n=int(sys.argv[1])if len(sys.argv)>1 else len(pairs)
    with ProcessPoolExecutor(int(os.environ.get("DOCKING_CROSSDOCK_WORKERS","3"))) as pool:
        for r in pool.map(run,pairs[:n],chunksize=2):print(*r,flush=True)
    if n>=100 and os.environ.get('DOCKING_DATA_ONLY')!='1':train()
