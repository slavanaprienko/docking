# Docking 0.19.0

**Leyden** is a new Plumbline profile for box-only CPU docking. It uses fixed receptor charges and the positions of polar hydrogens to rank poses. You can dock directly from a PDB or mmCIF file, or prepare the receptor once and reuse it for multiple queries.

## Box-only first-pose recovery

| Method | Valid ≤2 Å | Valid ≤1 Å | Mean s per query | AMD EPYC |
|---|---:|---:|---:|---:|
| **Plumbline Leyden** | **1,247 (45.0%)** | **483 (17.4%)** | 8.32 | 7713 |
| Plumbline Lanyard | 1,209 (43.6%) | 371 (13.4%) | 7.95 | 7713 |
| GNINA default | 1,063 (38.3%) | 370 (13.3%) | 52.78 | 9575F |

Leyden recovered 112 more valid first poses than Lanyard at 1 Å and 38 more at 2 Å. The clearest improvement is at 1 Å. The 95% interval for the paired gain was +2.60 to +5.71 percentage points at 1 Å and −0.01 to +2.76 at 2 Å. These are individual comparisons on benchmarks used during development.

Every workflow started with the same receptor, query conformer and search box. All 2,772 cases count, including failures. We required the same first pose to meet the symmetry-aware RMSD cutoff and pass all 20 physical checks before any separate relaxation. The timer includes startup, internal preparation, docking and output on the 2,766 cases with timings for every method. Each command used one CPU thread. Leyden and Lanyard ran 16 jobs concurrently, GNINA 32. Hardware and load differed.

We ran the Leyden command on all 2,772 cases in Linux. Every first pose matched the scored study byte for byte, so we reused its RMSD and physical checks. One query used formal charges when Gasteiger charge assignment failed.

[Results by benchmark](../README.md#the-five-cpu-benchmarks) · [All Plumbline profiles](../benchmarks/plumbline/RESULTS.md) · [Paired comparisons](../benchmarks/plumbline/galvani/evidence/paired.csv)

## What changed

Leyden adds 10 electrostatic and 13 polar contact terms to the score on a shortlist of up to 128 candidates. When we kept the candidates fixed, the refit with those terms recovered 1,247 valid poses at 2 Å. Refitting the original contacts alone recovered 1,208.

The full pipeline has **911 fitted coefficients and 20 settings**. The 521 parameters in the final model cover rescoring, movement and settings. The original 410 weights also select the shortlist. Leyden uses no neural network. [How the scoring and preparation work](../benchmarks/plumbline/galvani/README.md)

## Try it

After [installation](installation.md), run this example from the package root.

```sh
./bin/docking plumbline leyden \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/leyden.sdf --explain > build/decision.json
```

The SDF contains the ranked poses. The JSON explains the score difference between the winner and its strongest rival before voting. For repeated use, [cache the receptor](command-reference.md#prepare-a-leyden-receptor). Trim is still available for library and reference-guided docking, and Mooring for CUDA.

## Downloads

Choose `docking-0.19.0-Linux-x86_64.tar.gz` or `docking-0.19.0-Darwin-arm64.tar.gz` for the full package. Both include the models, examples, native binaries, Reduce and the AMBER charge table. Use `SHA256SUMS` to check your download. The `docking-native` archives contain only the standalone C++ tools and their example data.

Open `docking-0.19.0-cpu.html` locally to compare the results by dataset, RMSD cutoff and model size. The CSV covers 42 Plumbline profiles, four Trim profiles and five external CPU configurations.

The full downloads include software developed in the Richardson Lab at Duke University and by the University of California, San Francisco. [Third-party notices](../third_party/README.md)
