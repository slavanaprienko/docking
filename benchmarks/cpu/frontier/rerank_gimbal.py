"""Test flexible-side-chain ranking on frozen candidate lists."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys

import gemmi
import numpy as np
from rdkit import Chem
from docking.inputs import ligand_records,prepare_record,receptor_input,heavy_graph
from benchmarks.run import read_ccd_block
from docking.refine import precision as P,gimbal,rosette
from docking.site import site_coordinates

root=Path('build/frontier');native_path=Path('build/libdocking-rigid.dylib').resolve()

def run(row):
    panel,key=row['panel'],row['key'];source=root/'inputs'/panel/key;released=root/'released'/panel/key;out=root/'gimbal'/panel/key;out.mkdir(parents=True,exist_ok=True);dest=out/'selection.json'
    if dest.exists():return key,'cached'
    if not (released/'poses.sdf').exists():dest.write_text(json.dumps(dict(status=1)));return key,'missing'
    try:
        with TemporaryDirectory()as tmp:
            work=Path(tmp);receptor,chain=receptor_input(source/'protein.pdb',work,None);ccd,_=prepare_record(next(ligand_records(source/'query.sdf')),work,1,False)
            graph=heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ccd)).sole_block())[0]);names=tuple(a.GetProp('ccd_name')for a in graph.GetAtoms());elements=np.array([a.GetAtomicNum()for a in graph.GetAtoms()])
            xyz=np.stack([m.GetConformer().GetPositions()for m in Chem.SDMolSupplier(str(released/'poses.sdf'))]);r=json.loads((released/'ranking.jsonl').read_text().splitlines()[0]);energy=np.asarray(r['original_energy'])
            raw=P.physics.encode(receptor,ccd,names,xyz,native=P.library(native_path));gain,residues=gimbal.adaptation(raw)
            shape=np.zeros(len(xyz))
            if row['site']:
                points,els=site_coordinates(source/'site.sdf',with_elements=True);shape=P._scaled(rosette.score(xyz,elements,points,np.asarray(els)),.03)
            rank=np.log1p(np.arange(len(xyz)));scores={'gain':.75*P._scaled(gain,.3)-rank,
                'energy':P._scaled(-energy+.65*gain,.2)-.5*rank,
                'energy-site':P._scaled(-energy+.65*gain,.2)+.6*shape-.5*rank,
                'rigid-site':P._scaled(-energy,.2)+.6*shape-.5*rank,
                'strong-adaptation':P._scaled(-energy+1.3*gain,.2)+.6*shape-.5*rank}
            dest.write_text(json.dumps(dict(status=0,choices={k:int(np.argmax(v))+1 for k,v in scores.items()},adaptation=gain.tolist(),residues=residues)))
            return key,'ok',residues
    except Exception as ex:dest.write_text(json.dumps(dict(status=1,error=repr(ex))));return key,'failed',repr(ex)
if __name__=='__main__':
    roster='roster.json' if 'full'in sys.argv[1:] else 'pilot-roster.json'
    rows=[r for r in json.loads((root/roster).read_text())if r['panel']=='astex']
    with ProcessPoolExecutor(1)as pool:
        for result in pool.map(run,rows,chunksize=2):print(*result,flush=True)
