# Docking 0.17.0

Trim now ranks up to 24 candidate poses together when the pocket is defined by a search box alone. If you have a co-crystal structure with a different ligand in the same pocket, Trim can also use that ligand’s bound pose. We measured both modes with the same boxes.

On 2,229 cross-docks with the same search boxes, **Trim Deep recovered 1,098 valid first poses (49.3%) with the reference ligand and 857 (38.4%) with the box alone**. That’s 241 additional recoveries.

Across all 2,772 cases, box-only Trim Deep recovered **39.2%** in **3.44 seconds** per case on average. GNINA default recovered 38.3% in 52.78 seconds.

Using a reference ligand wherever one was available raised Trim Deep’s result across the full suite to **1,329 (47.9%)**, with a mean time of **4.67 seconds** per case.

## Four profiles, two pocket inputs

| Trim profile | Box only | Mean s | Reference | Mean s |
| --- | ---: | ---: | ---: | ---: |
| Deep | 1,088 (39.2%) | 3.44 | 1,329 (47.9%) | 4.67 |
| Cruise | 1,060 (38.2%) | 2.10 | 1,237 (44.6%) | 2.10 |
| Scout | 901 (32.5%) | 1.72 | 1,105 (39.9%) | 1.80 |
| Sprint | 439 (15.8%) | 1.21 | 774 (27.9%) | 1.24 |

Times are means for complete single-threaded commands on the same 2,766 cases. Six other cases failed preparation for at least one program before timing began. We requested up to nine poses and scored the first. A hit requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters checks before separate relaxation. Failures count as misses.

The benchmark includes 2,464 cross-docks and 308 redocks. The reference column uses a different co-crystallized ligand on 2,229 cases and the box alone on the other 543.

Box-only Deep recovered 25 more first poses than GNINA default. The 95% interval for the difference spans zero (−2.4 to +4.3 percentage points). Trim ran on an AMD EPYC 9654. The other engines ran separately on an AMD EPYC 9575F. The times reflect both the programs and the machines.

## What changed

- Scout, Cruise and Deep have a new box-only ranker, Passage. A tree model scores contacts and agreement across poses. A graph network estimates which ligand atoms fit well.
- Cruise and Deep also predict small changes in position and torsion angles. The neural ensemble scores poses after those corrections. Sprint uses the native score.
- The profile browser compares 12 settings per input mode. You can filter by benchmark, choose a mean time limit or inspect the speed–accuracy frontier for each mode. The [interactive chart](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-cpu.html) works offline.
- The release includes the [training roster and exclusions](https://github.com/slavanaprienko/docking/tree/v0.17.0/benchmarks/box), [per-case measurements](https://github.com/slavanaprienko/docking/tree/v0.17.0/benchmarks/trim/evidence) and a [reproduction guide](https://github.com/slavanaprienko/docking/tree/v0.17.0/benchmarks/trim). The new training roster excludes all 2,437 benchmark PDB identifiers. We used the benchmarks to compare design choices. The results describe this suite.

```sh
./bin/docking profiles --box-only --frontier
./bin/docking profiles --reference-guided --panel occupied
./bin/docking profiles --max-mean 3
```

## Download

Use the [Linux x86-64 package](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-Linux-x86_64.tar.gz) or [Apple Silicon package](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-Darwin-arm64.tar.gz) for Trim. Both contain the Python front end, native binaries, trained weights and examples. Follow the [installation guide](https://github.com/slavanaprienko/docking/blob/v0.17.0/docs/installation.md) for the five Python dependencies. The smaller native-only archives contain the C++ tools. This release updates CPU docking. Mooring’s CUDA workflow is unchanged.

[CPU results and paired comparisons](https://github.com/slavanaprienko/docking/blob/v0.17.0/benchmarks/trim/COMPARISON.md) · [All settings as CSV](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-cpu.csv) · [SHA256 checksums](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/SHA256SUMS) · [Release history](https://github.com/slavanaprienko/docking/releases)
