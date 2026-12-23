"""Prepare the exact 369 AlignDockBench template-query pairs."""
from pathlib import Path
import hashlib,io,json,shutil,tarfile
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

directory=Path('build/frontier/aligndock')
root=Path('build/frontier')
archive=directory/'AlignDockBench.tar.gz'
assert hashlib.md5(archive.read_bytes()).hexdigest()=='ca8d9076efa4b4661c74c47decee2ff1'
templates={}
reference={}
markers={}
with tarfile.open(archive,'r|gz') as stream:
    for m in stream:
        parts=Path(m.name).parts
        if not m.isfile()or len(parts)!=4:continue
        _,group,entry,name=parts
        template=group.split('_')[0]
        if entry==template and name in ('protein.pdb','ligand.sdf'):
            p=directory/'templates'/group/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(stream.extractfile(m).read())
            templates.setdefault(group,{})[name]=p
        elif entry!=template and name in ('ligand.sdf','template_ligand.sdf'):
            p=directory/'aligned'/group/entry/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(stream.extractfile(m).read())
            (reference if name=='ligand.sdf' else markers)[group,entry]=p
assert len(templates)==61 and len(markers)==369 and set(markers)<=set(reference)
rows=[]
for (group,entry),mark in sorted(markers.items()):
    key=group+'__'+entry
    d=root/'inputs/aligndock'/key
    ref=root/'answers/aligndock'/key
    d.mkdir(exist_ok=True,parents=True)
    ref.mkdir(exist_ok=True,parents=True)
    marker=templates[group]['ligand.sdf']
    site=Chem.SDMolSupplier(str(marker),removeHs=True)[0]
    supplied=Chem.SDMolSupplier(str(mark),removeHs=True)[0]
    assert Chem.MolToSmiles(site)==Chem.MolToSmiles(supplied)
    assert np.allclose(site.GetConformer().GetPositions(),supplied.GetConformer().GetPositions(),atol=.001)
    query=Chem.SDMolSupplier(str(reference[group,entry]),removeHs=True)[0]
    smiles=Chem.MolToSmiles(query,isomericSmiles=True)
    trial=Chem.AddHs(Chem.MolFromSmiles(smiles))
    params=AllChem.ETKDGv3()
    params.numThreads=1;params.randomSeed=17;params.maxIterations=250
    if AllChem.EmbedMolecule(trial,params):
        params.useRandomCoords=True
        if AllChem.EmbedMolecule(trial,params):
            (d/'preparation_failure').write_text('embedding')
            rows.append(dict(panel='aligndock',key=key,site=1,failed=True))
            continue
    if AllChem.MMFFHasAllMoleculeParams(trial):
        AllChem.MMFFOptimizeMolecule(trial,maxIters=200)
    Chem.MolToMolFile(Chem.RemoveHs(trial),str(d/'query.sdf'))
    assert Chem.MolToSmiles(Chem.MolFromMolFile(str(d/'query.sdf')))==smiles
    xyz=site.GetConformer().GetPositions()
    low,high=xyz.min(0),xyz.max(0)
    (d/'box.json').write_text(json.dumps([((low+high)/2).tolist(),np.maximum(20,high-low+8).tolist()]))
    for name,path in [('protein.pdb',templates[group]['protein.pdb']),('site.sdf',marker)]:
        target=d/name
        if not target.exists():target.symlink_to(path.resolve())
    shutil.copyfile(reference[group,entry],ref/'truth.sdf')
    rows.append(dict(panel='aligndock',key=key,site=1,failed=False))
(root/'aligndock-roster.json').write_text(json.dumps(rows,indent=2))
actual={g.split('_')[0].upper()for g,q in markers}|{q.upper()for g,q in markers}
print(len(rows),sum(r['failed']for r in rows),'preparation failures',len(actual),'PDB entries')
excluded=set((directory/'exclude.txt').read_text().splitlines())
print('missing from paper list',sorted(actual-excluded))
(directory/'exclude.txt').write_text('\n'.join(sorted(actual|excluded))+'\n')
