# Trim — CPU docking

Trim docks a query ligand into a known protein pocket. It accepts a positioned site molecule or a numerical search box. The native C++ engine performs conformational and rigid-body search, followed by chemistry-aware pose ranking and bounded physical correction. The default Precision workflow uses CPU PyTorch and LightGBM.

## Run Trim

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --threads 4 --out-dir build/trim-run
```

Use the [installation guide](../../docs/installation.md) to build the executable and the [CPU workflow](../../docs/workflows.md#trim-cpu-docking) for single ligands, library screening and explicit search boxes.

The default occupied-site workflow runs Weft for ligands with at least four RDKit rotatable bonds. Weft derives partial scaffold mappings from the site atom cloud, generates independent conformers and adds up to four frames to the search CCD. Generation has a 60-second wall-time limit. If it times out, the original CCD and Spinnaker ranking are used. Lower-flexibility queries use Spinnaker directly. Ordinary search boxes use wide ranking.

The final nine-pose shortlist is scored by two Ballast checkpoints and Rigging with equal standardized weights and a 0.15 selection threshold. The selected candidate is placed first before Fender corrects each requested pose. The native search seed defaults to 17, and Weft uses a fixed conformer generation seed of 17. The `--search-budget`, `--modes`, `--threads` and `--no-fender` options remain available. The calibrated `--pocket`, `--inlay` and earlier `--method` workflows use their earlier ranking procedures.

## Implementation

| Component | Location | Role |
|---|---|---|
| Native search | [`src/`](../../src/) | Conformer search, interaction fields, torsional and rigid-body optimization |
| CPU interface | [`__main__.py`](__main__.py) | Input preparation, search configuration and pose output |
| Candidate ranking | [`frontier.py`](frontier.py), [`quay.py`](quay.py), [`spinnaker.py`](spinnaker.py), [`physics/`](physics/) | Physical interaction features and learned candidate ordering |
| Conditioned conformers | [`weft.py`](weft.py), [`conditioning.py`](conditioning.py) | Independent search frames inferred from the site marker |
| Final selection | [`accurate.py`](accurate.py), [`ballast.py`](ballast.py), [`rigging.py`](rigging.py) | Three-model shortlist scoring and pose promotion |
| Site guidance | [`rosette.py`](rosette.py) | Geometry of the independently bound site molecule |
| Physical correction | [`fender.py`](fender.py), [`rigid/`](rigid/) | Local pose and strain adjustments |

The [release leaderboard](../../benchmarks/leaderboard/RELEASE.md) reports engine comparisons. [Model inventory](../../docs/models.md) records the bundled checkpoints. [Research configurations and per-case evidence](../../benchmarks/cpu/frontier/README.md) cover newer sampling, ranking and interaction models.
