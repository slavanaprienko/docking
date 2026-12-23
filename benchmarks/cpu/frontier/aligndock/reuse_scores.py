"""Reuse exact first-pose measurements when a later search returns the same record."""
from pathlib import Path
import json,sys
import numpy as np
from rdkit import Chem

root=Path('build/frontier/aligndock-runs')
mode=sys.argv[1]
used=0
for folder in (root/mode).iterdir():
    result=folder/'result.json';score=folder/'score.json'
    if not result.exists() or score.exists():continue
    current=json.loads(result.read_text())
    if current['status']:continue
    probe=Chem.SDMolSupplier(str(folder/'poses.sdf'))[0]
    graph=Chem.MolToSmiles(probe);xyz=probe.GetConformer().GetPositions()
    for old in sys.argv[2:]:
        prior=root/old/folder.name
        if not (prior/'score.json').exists():continue
        mol=Chem.SDMolSupplier(str(prior/'poses.sdf'))[0]
        if mol is not None and Chem.MolToSmiles(mol)==graph and np.array_equal(xyz,mol.GetConformer().GetPositions()):
            cached=json.loads((prior/'score.json').read_text());cached.update(current);cached['same_first_pose_as']=old
            score.write_text(json.dumps(cached));used+=1;break
print(mode,'reused',used)
