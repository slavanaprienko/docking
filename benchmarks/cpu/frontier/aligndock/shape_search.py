"""Add independently generated, template-aligned query conformers to native search."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import hashlib,json,shutil,sys,time
import gemmi
from rdkit import Chem
from docking.refine import __main__ as cli
from docking.inputs import heavy_graph
from benchmarks.run import read_ccd_block
from benchmarks.pose_ranking.archive import predict_guided

root=Path('build/frontier')
mode=sys.argv[1]
original=cli.predict

def add_shape(binary,receptor,ligand,center,size,**options):
    global mapped_count
    graph=heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block(), ligand.name)[0])
    names=[atom.GetProp('ccd_name') for atom in graph.GetAtoms()]
    mappings=[]
    if len(names)>=6:
        for probe in Chem.SDMolSupplier(str(shape_file)):
            if probe is None or probe.GetNumAtoms()!=len(names):continue
            match=probe.GetSubstructMatch(graph,useChirality=True)
            if len(match)!=len(names): continue
            positions=probe.GetConformer().GetPositions()
            mappings.append((3,[(name, positions[i].tolist()) for name,i in zip(names,match)]))
            if len(mappings)==6:break
    mapped_count=len(mappings)
    if not mappings:
        return original(binary,receptor,ligand,center,size,**options)
    options.pop('threads',None)
    base, guided=predict_guided(binary,receptor,ligand,center,size,mappings=mappings,arms='release',**options)
    pool=guided['release']
    pool['baseline_indices']=base['baseline_indices']
    pool['site_extra']=True
    pool['shape_extra']=True
    return pool

cli.predict=add_shape

def run(row):
    global shape_file,mapped_count
    key=row['key']
    source=root/'inputs/aligndock'/key
    output=root/'aligndock-runs'/mode/key
    output.mkdir(exist_ok=True,parents=True)
    if (output/'result.json').exists():return key,'cached'
    shape_file=root/'aligndock-runs/shape'/key/'poses.sdf'
    mapped_count=0
    start=time.perf_counter()
    status=1
    try:
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/'out'
            args=['--receptor',str(source/'protein.pdb'),'--ligand',str(source/'query.sdf'),
                  '--site',str(source/'site.sdf'),'--rosette','--threads','1','--seed','17','--out-dir',str(d),
                  '--site-search','1.6','--site-extra']
            if mode=='shape-search-early':args+=['--site-early']
            status=cli.main(args)
            if status==0:
                shutil.copyfile(d/'poses/ligand-1-poses.sdf',output/'poses.sdf')
                shutil.copyfile(d/'ranking.jsonl',output/'ranking.jsonl')
    except (Exception,SystemExit) as exc:
        (output/'error').write_text(repr(exc));status=1
    (output/'result.json').write_text(json.dumps(dict(status=status,seconds=time.perf_counter()-start,mapped_count=mapped_count)))
    return key,status,mapped_count

if __name__=='__main__':
    roster=json.loads((root/'aligndock-roster.json').read_text())
    roster.sort(key=lambda r:hashlib.sha256(('aligndock-v1-'+r['key']).encode()).digest())
    with ProcessPoolExecutor(3) as p:
        for row in p.map(run,roster,chunksize=2):print(*row,flush=True)
