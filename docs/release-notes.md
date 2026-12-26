# Docking 0.18.0

Plumbline docks one molecule in a known protein pocket on one CPU thread. Supply the protein, a query molecule and a box. A physics-inspired search generates candidate poses. A fitted equation ranks their contacts with the protein and strain within the ligand. You can inspect the contribution of each term to the winning pose.

## Box-only docking

| CPU method | Counted parameters | Valid first poses | Mean seconds | AMD EPYC |
|---|---:|---:|---:|---:|
| Plumbline Lanyard | 969 | 1,209 / 2,772 (43.6%) | 7.95 | 7713 |
| Plumbline Lugwall | 498 | 1,190 / 2,772 (42.9%) | 7.68 | 7713 |
| GNINA default | External | 1,063 / 2,772 (38.3%) | 52.78 | 9575F |
| GNINA fast | External | 976 / 2,772 (35.2%) | 36.63 | 9575F |
| Plumbline Sprit | 100 | 971 / 2,772 (35.0%) | 4.92 | 7713 |
| AutoDock Vina | External | 665 / 2,772 (24.0%) | 53.18 | 9575F |

The box-only runs share the same receptor, query conformer and pocket definition. Each first pose must be within 2 Å of the experimental pose and pass all 20 PoseBusters checks before separate relaxation. Failures count as misses. Timings cover 2,766 shared cases. The machines and concurrent loads differ.

Lanyard led GNINA default on four of five benchmarks. GNINA led by seven cases on Wierbowski. At 1 Å with the same checks, the overall counts were 371 and 370. The public benchmarks informed development. They measure performance on these cases, with no claim of an independent test on new protein families.

The [README](../README.md) covers the five benchmarks, Trim with and without a reference ligand, the separate Mooring GPU study and the limits of pose recovery as a measure of virtual screening. The [Plumbline study](../benchmarks/plumbline/README.md) includes all 41 measured configurations, the [parameter counts](../benchmarks/plumbline/ARCHITECTURE.md) and [controlled experiments](../benchmarks/plumbline/VALIDATION.md).

## Try the new command

After [installation](installation.md), run the following example from the unpacked folder.

```sh
./bin/docking plumbline lanyard \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/lanyard.sdf --explain > build/decision.json
```

Use `lugwall` or `sprit` in place of `lanyard` for a smaller equation. Give each run new output paths. Trim remains available through `./bin/docking cpu` for library and reference-guided workflows. Mooring runs through `./bin/docking gpu` with the [CUDA environment](installation.md#set-up-cuda-for-mooring).

## Downloads

For the full command-line tools, choose `docking-0.18.0-Linux-x86_64.tar.gz` or `docking-0.18.0-Darwin-arm64.tar.gz`. Both include source, models, examples and native binaries. The `docking-native` archives contain only the standalone C++ tools and their example data. Use `SHA256SUMS` to check the files.

Open `docking-0.18.0-cpu.html` locally to compare the programs and explore tradeoffs by dataset, cutoff and model size. The CSV contains all measured Plumbline profiles and the external controls. The [Trim tables](../benchmarks/trim/COMPARISON.md) give the reference-guided comparison.
