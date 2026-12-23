# Trim — CPU docking

Trim docks a query ligand into a known protein pocket. It accepts a positioned site molecule or a numerical search box. The native C++ engine performs conformational and rigid-body search, followed by chemistry-aware pose ranking and bounded physical correction.

## Run Trim

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --rosette --threads 4 --out-dir build/trim-run
```

Use the [installation guide](../../docs/installation.md) to build the executable and the [CPU workflow](../../docs/workflows.md#trim-cpu-docking) for single ligands, library screening and explicit search boxes.

## Implementation

| Component | Location | Role |
|---|---|---|
| Native search | [`src/`](../../src/) | Conformer search, interaction fields, torsional and rigid-body optimization |
| CPU interface | [`__main__.py`](__main__.py) | Input preparation, search configuration and pose output |
| Pose ranking | [`precision.py`](precision.py), [`quay.py`](quay.py), [`physics/`](physics/) | Physical interaction features and learned candidate ordering |
| Site guidance | [`rosette.py`](rosette.py) | Geometry of the independently bound site molecule |
| Physical correction | [`fender.py`](fender.py), [`rigid/`](rigid/) | Local pose and strain adjustments |

The [CPU leaderboard](../../benchmarks/leaderboard/CPU.md) reports released engine comparisons. [Research configurations and per-case evidence](../../benchmarks/cpu/frontier/README.md) cover newer sampling, ranking and interaction models.
