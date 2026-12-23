"""Rerank the frozen nine-pose lists without reading benchmark references."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys

import numpy as np
from rdkit import Chem
from docking.inputs import ligand_records, prepare_record, receptor_input, heavy_graph
from benchmarks.run import read_ccd_block
from docking.refine import precision as P, meridian, sextant, quay
from docking.site import site_coordinates
import gemmi

root=Path('build/frontier');native_path=Path('build/libdocking-rigid.dylib').resolve()
mode=sys.argv[1] if len(sys.argv)>1 else 'current'

def run(row):
    panel,key=row['panel'],row['key'];source=root/'inputs'/panel/key;released=root/'released'/panel/key;out=root/f'rerank-saved-{mode}'/panel/key
    out.mkdir(parents=True,exist_ok=True);dest=out/'selection.json'
    if dest.exists():return panel,key,'cached'
    if not (released/'poses.sdf').exists():
        dest.write_text(json.dumps(dict(status=1)));return panel,key,'missing'
    try:
        with TemporaryDirectory() as tmp:
            work=Path(tmp);receptor,chain=receptor_input(source/'protein.pdb',work,None)
            record=next(ligand_records(source/'query.sdf'));ccd,_=prepare_record(record,work,1,False)
            graph=heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ccd)).sole_block())[0])
            names=tuple(a.GetProp('ccd_name')for a in graph.GetAtoms());elements=np.array([a.GetAtomicNum()for a in graph.GetAtoms()])
            poses=list(Chem.SDMolSupplier(str(released/'poses.sdf')));before=list(Chem.SDMolSupplier(str(released/'before.sdf')))
            xyz=np.stack([m.GetConformer().GetPositions()for m in poses]);initial=np.stack([m.GetConformer().GetPositions()for m in before])
            assert xyz.shape==initial.shape and xyz.shape[1]==len(elements)
            rank=json.loads((released/'ranking.jsonl').read_text().splitlines()[0]);energy=np.asarray(rank['original_energy'])
            assert len(energy)==len(xyz)
            native=P.library(native_path)
            finals=P.physics.encode(receptor,ccd,names,xyz,native=native).matrix()
            starting=P.physics.encode(receptor,ccd,names,initial,native=native).matrix()
            if row['site']:
                marker,marker_elements=site_coordinates(source/'site.sdf',with_elements=True)
                s1=sextant.scores(root/'sextant.txt',xyz,elements,marker,marker_elements,energy,finals)
                s0=sextant.scores(root/'sextant.txt',initial,elements,marker,marker_elements,energy,starting)
            else:
                marker=marker_elements=None
                s1=meridian.scores(root/'meridian.txt',finals,energy,len(elements))
                s0=meridian.scores(root/'meridian.txt',starting,energy,len(elements))
            rank_cost=np.log1p(np.arange(len(xyz)))
            choices={}
            if mode=='quay':
                feature='shortlist' if row['site']else 'short_box';name='quay-'+feature
                config=json.loads((root/(name+'.json')).read_text());f=quay.shortlist_features(xyz,elements,energy,finals,
                        np.asarray(rank['atom_adjustment']),np.asarray(rank['displacement_A']),marker,marker_elements)
                scores=quay.load(str((root/(name+'.txt')).resolve())).predict(f,num_threads=1)
                choices['quay']=int(np.argmax(scores-config['penalty']*rank_cost))+1
            for label,scores in [('final',s1),('initial',s0),('consensus',.5*(P._scaled(s1)+P._scaled(s0)))]:
                value=P._scaled(scores,.2)
                for penalty in (0.,.3,.6,1.0):
                    choices[f'{label}-{penalty}']=int(np.argmax(value-penalty*rank_cost))+1
            dest.write_text(json.dumps(dict(status=0,choices=choices)))
            return panel,key,'ok'
    except Exception as error:
        dest.write_text(json.dumps(dict(status=1,error=repr(error))))
        return panel,key,'failed',repr(error)

if __name__=='__main__':
    rows=[r for r in json.loads((root/'roster.json').read_text())if r['panel']=='astex']
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(run,rows,chunksize=3):print(*r,flush=True)
