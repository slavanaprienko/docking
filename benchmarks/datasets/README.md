# Benchmark datasets

## Expanded cross-docking datasets

The current known-pocket CPU suite contains 2,772 cases across Astex Non-native, PoseX-CD, PoseBusters v2, Wierbowski and Tide. The [expansion protocol and registration records](../cpu/extension/README.md) cover the 678 added cases, exact rosters, source hashes and preparation commands. [Frozen cohorts](../leaderboard/COHORTS.md) lists each full roster and information regime. For accuracy and throughput, see the [benchmark results](../leaderboard/README.md).

## Source archives

The checkout includes public PDB and CCD fixtures and benchmark rosters. The larger datasets below are optional downloads. Keep them under `benchmarks/datasets/` when a benchmark calls for them. The [RCSB PDB usage policy](https://www2.rcsb.org/pages/usage-policy) covers its deposited files and API data.

- `posebusters_paper_data.zip` contains 85 Astex Diverse Set cases and all 428 PoseBusters cases from the authors' archive. The supplied MD5 `f004ac7c4e68317b5348497d2bb6bee6` was verified. `posebusters-v2-ids.txt` selects the 308 cases in the later benchmark. [Authors' archive](https://zenodo.org/records/8278563), [PoseBusters v2 explanation](https://github.com/maabuu/posebusters/issues/16).
- `LIT-PCBA_full.tar.gz` is the screening dataset published by the authors. The archive contains 15 targets with compound libraries and assay labels. [LIT-PCBA downloads](https://lab.drugdesign.unistra.fr/datasets/lit-pcba/).
- `CASF-2016-DESPOT.tar.gz` contains the CASF-2016 poses and scores distributed with DESPOT. The published MD5 `2c774e65b3e1e4a2e0a5e7e467217f8d` was verified. [DESPOT benchmark archive](https://zenodo.org/records/22234751).
- `downsampled_CrossDocked2020_types.tar.gz` contains the official downsampled pose indices. The full coordinate archive is 44 GB, which exceeds the available disk space on this Mac. [CrossDocked2020 downloads](https://bits.csb.pitt.edu/files/crossdock2020/v1.0/).
- `dude-z/` is the local destination for optional DUDE-Z ligand and decoy libraries and Extrema charge classes. [DUDE-Z benchmark](https://dudez.docking.org/).

The engine's [Astex runner](../astex.py) uses deposited receptor mmCIF and CCD ligand files for the full 85-case panel. Those native inputs are under [astex](../astex/). The LIT-PCBA and DUDE-Z files are screening data. They have no pose-recovery scores in the checkpoint.
