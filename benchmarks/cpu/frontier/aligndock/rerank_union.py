"""Combine the independently generated AlignDockBench shortlists without reference poses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from rdkit import Chem
import gemmi

from docking.inputs import ligand_records, prepare_record, receptor_input, heavy_graph
from benchmarks.run import read_ccd_block
from docking.refine import precision as P, sextant, rosette
from docking.site import site_coordinates

root=Path('build/frontier'); native_path=Path('build/libdocking-rigid.dylib').resolve()
arms=('baseline','1.6','extra','shape-search')

def run(row):
    key=row['key'];source=root/'inputs/aligndock'/key;out=root/'aligndock-runs/accord'/key
    out.mkdir(parents=True,exist_ok=True);dest=out/'selection.json'
    if dest.exists():return key,'cached'
    try:
        mols=[];energies=[];where=[];rank_weights=[];arm_index=[]
        for i,arm in enumerate(arms):
            folder=root/'aligndock-runs'/arm/key
            poses=list(Chem.SDMolSupplier(str(folder/'poses.sdf')))
            report=json.loads((folder/'ranking.jsonl').read_text().splitlines()[0])
            mols.extend(poses);energies.extend(report['original_energy']);where.extend((arm,j)for j in range(len(poses)))
            rank_weights.extend(1/(1+np.arange(len(poses)))**1.35);arm_index.extend([i]*len(poses))
        xyz=np.stack([m.GetConformer().GetPositions()for m in mols]);e=np.asarray(energies);weights=np.asarray(rank_weights);arm_index=np.asarray(arm_index)
        with TemporaryDirectory() as tmp:
            work=Path(tmp);receptor,chain=receptor_input(source/'protein.pdb',work,None)
            ccd,_=prepare_record(next(ligand_records(source/'query.sdf')),work,1,False)
            graph=heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ccd)).sole_block())[0]);names=tuple(a.GetProp('ccd_name')for a in graph.GetAtoms());z=np.array([a.GetAtomicNum()for a in graph.GetAtoms()])
            native=P.library(native_path);raw=P.physics.encode(receptor,ccd,names,xyz,native=native).matrix()
            marker,els=site_coordinates(source/'site.sdf',with_elements=True)
            prediction=P._scaled(sextant.scores(root/'sextant.txt',xyz,z,marker,els,e,raw),.2)
            shape=P._scaled(rosette.score(xyz,z,marker,np.asarray(els)),.03)
            # Symmetry-aware agreement between two predictions in the same
            # receptor frame, without reference coordinates or ligand fitting.
            match=graph.GetSubstructMatches(graph,uniquify=False,useChirality=True,maxMatches=64)
            d2=np.full((len(xyz),len(xyz)),np.inf)
            for perm in match:
                delta=xyz[:,None]-xyz[None,:,np.asarray(perm),:]
                d2=np.minimum(d2,np.square(delta).sum(-1).mean(-1))
            support=np.exp(-d2/(2*1.25**2))*weights[None]
            consensus=np.column_stack([support[:,arm_index==i].max(1)for i in range(len(arms))])
            vote=P._scaled(consensus.sum(1),.12)
            favored=P._scaled(consensus@np.array([.65,.85,1.,1.5]),.12)
            values={'vote':vote,'favored':favored,'sextant':prediction,'chemical':shape,
                    'vote-sextant':vote+prediction,'favored-sextant':favored+prediction,
                    'favored-half':favored+.5*prediction,'favored-chemical':favored+.5*shape,
                    'shape-biased':favored+.5*prediction+.5*shape}
            picks={label:where[int(np.argmax(score))]for label,score in values.items()}
            dest.write_text(json.dumps(picks));return key,'ok'
    except Exception as error:
        (out/'error').write_text(repr(error));return key,'failed',repr(error)

if __name__=='__main__':
    roster=json.loads((root/'aligndock-roster.json').read_text())
    with ProcessPoolExecutor(1) as pool:
        for row in pool.map(run,roster,chunksize=2):print(*row,flush=True)
