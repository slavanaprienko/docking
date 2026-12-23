# Trim on a CPU with an independent site ligand

The baseline is a local replay of the 0.11.0 workflow on Apple M2. It recovered 159 first poses, compared with 160 in the published Linux run. We compare changes to the local replay so every row uses the same machine and inputs.

| Method | Valid first poses | Gained | Lost | Outside earlier receptor study |
|---|---:|---:|---:|---:|
| Rosette, full | 200/463 (43.2%) | 61 | 20 | 100/176 |
| Rosette, half | 195/463 (42.1%) | 62 | 26 | 95/176 |
| Inlay, full | 186/463 (40.2%) | 38 | 11 | 86/176 |
| Rosette, quarter | 178/463 (38.4%) | 57 | 38 | 87/176 |
| Trim, local control | 159/463 (34.3%) | — | — | 68/176 |

Gains and losses are paired against the local control. For full Rosette the increase is 8.9 percentage points, with a 95% group-bootstrap interval of 5.0 to 14.0 points. We measured first poses before separate relaxation. A hit requires aligned symmetry-aware heavy-atom RMSD at most 2 Å and all 20 validity checks on that pose.

## Run the comparison

Use the [Independent Pocket protocol](../README.md) on all 463 cases with the same independent query conformer, processed protein and site ligand for each case. Use Python 3.12, the repository requirements, and a Release build with the native refiner enabled. The following command runs one prediction. Use the supplied starting SDF and the heavy-atom site in the receptor frame.

```sh
./bin/docking cpu --receptor receptor.pdb --site site.sdf --ligand start.sdf \
  --seed 17 --threads 1 --rosette --search-budget full --out-dir results
```

For the control omit `--rosette`. To test the simpler element-based score replace it with `--inlay`. To reduce search work select `--search-budget half` or `--search-budget quarter`. Only the molecule already present in the receptor supplies site information. No query crystal pose enters the engine. Both site scores are optional and require a positioned site or co-crystal ligand.

The control uses only the site's bounds. Inlay rewards bidirectional shape overlap with a penalty for mismatched elements. Rosette also compares the chemical neighborhood of each pair of atoms. It counts nearby elements in four smooth shells centered at 1.45, 2.45, 3.6 and 5 Å. The first retained candidate supplies internal query distances, so the descriptor is calculated once per ligand. Each pose supplies its own spatial distances. Trim adds the centered overlap score to the existing ranking terms before selecting and adjusting the shortlist. Neither method changes the native search at a given budget.

| Search budget | Initial starts | Box restarts | Basin restarts | Initial conformers |
|---|---:|---:|---:|---:|
| Full | 768 | 256 | 128 | 120 |
| Half | 384 | 128 | 64 | 60 |
| Quarter | 192 | 64 | 32 | 30 |

## Audit

Run `python benchmarks/independent/trim/report.py` from the repository root. It recomputes each joint hit from the RMSD and 20 flags in [poses.csv](poses.csv). Each pose digest covers the first heavy-atom SDF record reserialized with RDKit and a blank title. The checker requires one row per method and case. It uses the frozen roster and the 38-group paired bootstrap described in the [parent benchmark](../README.md). The 176-case subset omits receptors overlapping the earlier PoseBusters study. This subset also informed earlier research.

This is a retrospective development comparison. We examined benchmark results while selecting methods. The weights of the inherited ranking models stayed fixed. We tested stronger element weighting and applying site scoring earlier in candidate selection. We first evaluated Rosette on saved candidate pools, then regenerated all 463 predictions from the CPU entry point. Every full-budget first pose matched its replay byte for byte. Identical pose and receptor files reused the same evaluation. No separate relaxation was run.

## Library timing

[Elapsed times](timing.csv) cover the entire command on an Apple M2, including process startup, input preparation and writing nine poses per ligand. From receptors with exactly seven queries, we took the first five for one thread and first six for two threads after sorting by the SHA-256 digest of `library17` followed by the four-character receptor code. Each method ran once per library. The order rotated across libraries. Divide total elapsed time by total ligands within a method and thread count. The two timing samples overlap and differ in size. Compare methods within the same column. The full 463-case accuracy run used one thread per case.

- `release` uses the 0.11.0 Python workflow and original native refinement library. All rows use the same archive executable, with full search for both controls.
- `fast` uses the updated tree evaluator and cached receptor typing with unchanged ranking.
- `pipeline` additionally overlaps native search and ranking. For two threads, one worker runs each stage. Only one search process handles the queue.
- `full`, `half` and `quarter` use Rosette. The two-thread runs enable pipelining.

These are small batches with a single receptor per command. They measure throughput on this sample. Hardware, ligand complexity, startup costs and library size all matter.

| Workflow | One thread, 35 ligands (s/ligand) | Two threads, 42 ligands (s/ligand) |
|---|---:|---:|
| 0.11.0 control | 0.4701 | 0.4074 |
| Updated control | 0.4030 | 0.3675 |
| Updated control with pipeline | — | 0.3097 |
| Rosette full | 0.4045 | 0.3019 |
| Rosette half | 0.2993 | 0.2313 |
| Rosette quarter | 0.2531 | 0.2133 |

The updated control preserved all ranked SDFs byte for byte on both timing samples. Each timed Rosette first pose reproduced its corresponding single-ligand coordinates at SDF precision.
