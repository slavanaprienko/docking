"""Inventory the two Astex archive lists and exact entry overlaps."""
import json,csv,collections,sys
from pathlib import Path
p=Path(sys.argv[1]) / 'benchmarks'
train={x['entry'].upper() for x in json.load(open(p/'pose_ranking/development.json'))['items']}
train.update(x['pdb'].upper() for x in csv.DictReader(open(p/'pose_refinement/physics/training.csv')))
files=Path('astex_non_native_set.tar.gz.list').read_text().splitlines()
pairs=[tuple(x.upper() for x in f.split('/')[1:3]) for f in files if f.endswith('/protein.mol2')]
sites={tuple(x.upper() for x in f.split('/')[1:3]) for f in files if f.endswith('/ligand001.pdb')}
native={f.split('/')[1].upper() for f in Path('astex_diverse_set.tar.gz.list').read_text().splitlines() if f.endswith('/ligand.mol')}
assert len(set(pairs))==1112 and all(b in native and a!=b for b,a in pairs)
out=csv.writer(open('astex.csv','w'),lineterminator='\n')
out.writerow(['query','receptor','site','train_entry_overlap'])
for pair in pairs:out.writerow([*pair,int(pair in sites),int(bool(set(pair)&train))])
for yes in (True,False):
 rows=[p for p in pairs if (p in sites)==yes]
 print(yes,len(rows),len({p[0] for p in rows}),sum(bool(set(p)&train) for p in rows))
ids=[x[:4].upper() for x in open(p/'datasets/posebusters-v2-ids.txt')]
print('PB',len(ids),len(set(ids)&train))
