# AlignDockBench

Trim 0.14.0 recovered 292 of 369 query poses within 2 Å (79.1%), including 273 that also passed all 20 physical checks (74.0%). Every invocation completed. Mean wall time per ligand was 5.38 seconds (median 5.19 seconds) on an AMD EPYC 7713.

## Data and inputs

We used the complete [AlignDockBench archive](https://doi.org/10.5281/zenodo.15395813) from [Bergues et al.](https://arxiv.org/html/2506.06305v2#S4), containing 369 template-query pairs in 61 groups. The archive SHA-256 is `a6ad80cb3c9f22a67064f52dbbd48f79d0036814f593cd8bdf18dca8fc563f1b`. The benchmark favors chemically and geometrically related ligands in structurally similar pockets, as described in the publication's dataset construction.

- Each template contributes its own protein and bound ligand from the archive. We verified that the supplied per-query template ligand matches that group's bound molecule in chemistry and coordinates.
- Recover the query's isomeric SMILES from the supplied ligand record. Generate its starting geometry independently using RDKit 2023.09.5, ETKDGv3 with seed 17 and one thread, followed by up to 200 MMFF iterations when parameters are available. Remove explicit hydrogens before writing the input SDF. All 369 molecules embedded successfully.
- Use `--site` to supply the template molecule, which locates the pocket and supplies heavy-atom positions and elements to Rosette. Keep the experimental query coordinates and query receptor out of the prediction command. Score against the archive's aligned query pose.

The corresponding invocation from the released source package, with its native binaries installed, is

```sh
python bin/docking cpu --receptor protein.pdb --site site.sdf \
  --ligand query.sdf --rosette --seed 17 --threads 1 \
  --out-dir result
```

The `protein.pdb` and `site.sdf` are the template's protein and ligand, and `query.sdf` is the independently embedded query. All 369 predictions use the packaged 0.14 CLI with site-guided search, Quay ranking and the Fender physical correction.

## Accuracy and timing

Evaluate the first ranked pose in the supplied receptor coordinate frame, using symmetry-aware heavy-atom RMSD without fitting the predicted ligand to the reference. The geometric endpoint is RMSD <2 Å. The joint endpoint applies the 20 checks in PoseBusters 0.4.4 with RDKit 2024.09.1 to the same pose and template receptor, with RMSD ≤2 Å. Both RMSD measurements are recorded. Missing outputs and failed checks count as misses. The workflow includes Fender's bounded local correction before output. No separate relaxation was applied.

The run timed fresh Python processes from launch through pose output on an AMD EPYC 7713. Each invocation used one pinned logical CPU, one search thread and numerical library thread counts of one. Up to 16 independent invocations ran concurrently. Time excludes shared input generation and subsequent evaluation.

Other methods' results come from Table 1 of the [published AlignDockBench comparison](https://arxiv.org/html/2506.06305v2#S4). Their ligand preparation, runtime environments and RMSD implementation differ from this run. Geometric percentages use all 369 pairs, including unsuccessful predictions. The published physical-validity comparison uses a subset of 263 reference-valid ligands (Figure S11). The full-panel joint scores in our README are available for Trim. The numerical comparison is a comparison of reported performance on the same pair list, with different preparation and compute.

## Verify the result

[Per-case outcomes](outcomes.csv) contain the template group, query identifier, process exit status, both RMSD measurements, wall time and the 20 binary physical checks. Physical checks were evaluated for geometrically successful predictions. Blank flags for geometric misses contribute zero joint hits.

Run `python3 benchmarks/aligndock/check.py` from the checkout root to validate the roster and derive the reported totals. The dataset structures and predicted poses are required to recompute the physical and geometric measurements themselves.
