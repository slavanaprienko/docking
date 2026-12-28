# Leyden

Leyden is a Plumbline profile for docking into a known pocket on one CPU thread. The pocket definition is a box. The receptor supplies the charges and hydrogen positions used to judge whether a proposed pose makes plausible polar contacts.

**The strongest result is the number of close matches.** With a tolerance of 1 Å, Leyden recovered 483 physically valid first poses. Lanyard recovered 371 and GNINA default 370. The primary benchmark cutoff is 2 Å. Both columns use the same first pose, with all 20 checks required on that pose.

| Box-only method | Valid ≤2 Å, all 2,772 | Valid ≤1 Å, all 2,772 | Valid ≤2 Å, independent 2,229 | Valid ≤1 Å, independent 2,229 |
|---|---:|---:|---:|---:|
| Leyden | 1,247 | 483 | 974 | 351 |
| Lanyard | 1,209 | 371 | 945 | 247 |
| GNINA default | 1,063 | 370 | 816 | 255 |

On the independent subset, a different bound ligand defined the box. No query crystal coordinates were needed to locate those pockets. The remaining 543 cases used information from the experimental query to define the site during benchmark setup. See the [input policy](../../../docs/cpu-comparison.md#what-information-did-the-engines-receive) and [results by benchmark](../RESULTS.md).

## Dock one molecule

Use the [full CPU download](../../../docs/installation.md) or [build Reduce](../../../docs/installation.md#build-reduce-for-leyden) alongside the native engine. Run the commands from the package root with the CPU environment activated. Use a new output path for every command.

```sh
./bin/docking plumbline leyden \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/leyden.sdf --explain > build/decision.json
```

The SDF lists up to nine distinct modes with one-based ranks. The JSON lists the selected candidate indices, scores, coefficient counts and any ligand strain corrections. Use `--modes 1` to keep only the winner. Scores compare poses of the same molecule in the same run. They do not estimate binding affinity.

## Reuse a receptor

```sh
./bin/docking plumbline prepare \
  --receptor benchmarks/structures/3PTB.cif --chain A --out build/trypsin
./bin/docking plumbline leyden \
  --receptor build/trypsin --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/cached.sdf
cmp build/leyden.sdf build/cached.sdf
```

The preparation step accepts a PDB or mmCIF structure, optionally gzip-compressed. It receives neither the query ligand nor the search box. Keep the three files in the output directory together.

| File | Purpose |
|---|---|
| `receptor.pdb`, `receptor.cif` or `receptor.mmcif` | The source structure used by the unchanged docking search |
| `fields.npz` | Atomic positions, charges, local density and polar contact geometry |
| `report.json` | Chain and model selection, preparation counts, checksums and elapsed time |

The cache records the chain selection. Both the receptor and the fields are checked against the saved digests on each use. Prepare a new directory when you change the structure, chain or Reduce build. A bad checksum stops the run. A completed cache can be reused without running Reduce.

## What the polar terms contributed

A comparison with Lanyard changes several parts of the pipeline. We also kept the 128 nominees and initial coordinate corrections fixed for each benchmark case. Only the scoring equation changed. Its values affect the neighborhood vote and the small displacement of the selected pose.

| Same candidates in 2,772 cases | Valid ≤2 Å | Valid ≤1 Å |
|---|---:|---:|
| Meridian, the original contact score | 1,217 | 447 |
| Refit the contact terms alone | 1,208 | 454 |
| Leyden, refit with fixed charges and oriented hydrogens | 1,247 | 483 |
| Research comparison with pKa estimates and flips | 1,251 | 486 |

Adding the polar terms to the contact refit recovered 39 more cases at 2 Å and 29 more at 1 Å. At 2 Å there were 80 gains and 41 losses, a gain of 1.41 percentage points (individual 95% interval +0.50 to +2.56). The more elaborate preparation added four cases at 2 Å. It required a separate pKa calculation, which failed in five cases. Those five used the original Meridian prediction. The [control rows](evidence/controls.csv.gz) come from this scoring comparison. Only the released Leyden command appears in the timing table for these four equations.

### Separate validation by protein family

We repeated the comparison on **11,965 validation pairs from 181 protein families** outside the fitting split. The outcome here is geometry alone, measured after voting and movement and before final physical checks. Four failed searches count as misses.

| Scoring change | First pose ≤2 Å |
|---|---:|
| Original 410 contact weights with the same motion model | 5,181 |
| Refit the 410 weights on the new candidate lists | 5,280 |
| Refit with fixed AMBER charges and oriented polar hydrogens | 5,364 |
| Refit with pKa estimates and possible Asn, Gln and His flips | 5,363 |

The 23 extra terms gained 229 pairs and lost 145 against the contact-only refit. The net change was **+84 pairs**, or +0.70 percentage points. The individual 95% interval was +0.32 to +1.07 points. This comparison supports using the polar terms. We saw little difference between the two preparation methods. We kept the simpler one.

Training used 27,167 informative candidate lists from 659 families. Of the 32,663 training pairs, 5,485 lists did not distinguish better from worse candidates, nine searches failed and two preparations were incomplete. The split excludes the benchmark PDB identifiers from fitting. Related proteins and ligands can still occur across datasets.

[Validation rows](evidence/validation.csv.gz) · [Model and input digests](evidence/validation.json) · [Fitted coefficients](evidence/models.json) · [Paired estimates](evidence/paired.csv)

## How the score works

1. **Prepare the protein.** [Reduce](../../../third_party/README.md) orients hydrogens with heavy atoms fixed and side-chain flips disabled. [Charge assignment](charges.py) combines hydrogen charges with their parent heavy atoms, averages two neutral histidine templates and recognizes disulfide bonds. Incomplete residues retain formal ionic centers where available. The report counts these residues. Leyden does not rebuild missing atoms or run molecular dynamics.
2. **Search the box.** The three grid searches see the original receptor. A 410-coefficient [Lugsail score](../weights/lugsail.json) and a penalty for contacts with structural cofactors select up to 128 candidates.
3. **Rescore the shortlist.** The query graph supplies donor and acceptor roles and Gasteiger charges. If charge assignment fails, Leyden uses formal charges and reports `ligand_charge_fallback`. On each candidate, the second score adjusts all 410 contact terms and uses 10 electrostatic and 13 polar contact measurements. The [measurements](fields.py) include a smoothed electrostatic potential, the direction of the donor hydrogen, competition for hydrogen bonds and overlap with nearby atoms.
4. **Choose and move the poses.** Candidates vote for binding modes using symmetry-aware distances. The vote discounts repeated poses. A 68-coefficient [motion equation](../weights/astrolabe-force.json) makes bounded corrections. The output checks can repair severe clashes and ligand strain. No separate post-docking relaxation is part of the reported benchmark.

The final model accounts for 433 scoring coefficients, 68 motion coefficients and 20 settings. That adds up to **521**. The first stage needs its original 410 weights independently to select candidates. Counting both stages gives **911 fitted coefficients and 20 settings**, or **931** overall. The count excludes fixed chemical tables, geometric definitions and shared search constants. No neural model enters the calculation.

With `--explain`, `explanation.terms` separates the original contributions (`nomination.`), their changes (`adjustment.`), the electric terms (`amber.`) and polar contacts (`oriented.`). The contribution differences sum to `gap.linear`. The cofactor penalty and neighborhood vote account for the rest of `gap.total`. This explains the choice before coordinate corrections.

## Reproduce the release

Run the following checks offline in the CPU environment. They verify the fitted files and the timing and evaluation records before recomputing the paired differences. The [paired bootstrap](paired.py) uses 10,000 draws with seed 17. It resamples receptor groups within each benchmark and protein families in the external validation set. The intervals cover individual comparisons. We assessed multiple alternatives during development.

```sh
python -m benchmarks.plumbline.ledger benchmarks/plumbline/evidence/leyden
python -m benchmarks.plumbline.galvani.comparison --check
python -m benchmarks.plumbline.publication --check
python -m unittest discover -s benchmarks/plumbline/galvani -t .
```

For a new timing run, use the full Linux package or an equivalent build with Reduce at `build/reduce`. Prepare the [eight input panels](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docs/suite.md) and put only the input tree under `$R/inputs`. Each invocation sees `protein.pdb`, `query.sdf` and `box.json`. The clock covers startup through writing up to nine poses, including fresh receptor preparation. On a smaller host, reduce `--workers`.

```bash
R="$PWD/build/leyden-repeat"
python -m benchmarks.plumbline.galvani.replay "$R/inputs" "$R/leyden" --workers 16
(cd "$R" && find leyden -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > first.sha)
```

Transfer the predictions, inputs and hashes to the separate scoring machine. Use the pinned benchmarking repository as `B` and the [evaluation environment](../PROTOCOL.md#scoring) as `SCORE`. The first command checks the transferred files. The last joins the clock and evaluation by case and first-pose digest and writes a new ledger at `$R/results/leyden`.

```bash
(cd "$R" && sha256sum --quiet -c first.sha)
PYTHONPATH="$B:$PWD" "$SCORE" -m benchmarks.box.judge \
  "$B" "$R/inputs" "$R/scores.csv.gz" "$R/leyden" --workers 16 --ranks 1
python -m benchmarks.plumbline.galvani.receipts \
  "$R/leyden" "$R/scores.csv.gz" "$R/results/leyden"
```

The [release ledger](../evidence/leyden.json) records the search and library hashes, the calibration, the preparation inputs and the timing protocol. The [scores](../evidence/leyden.csv.gz) include the 20 checks and RMSD for each first pose. The [times](../evidence/leyden.times.csv.gz) include elapsed and CPU seconds. [Receipts](receipts.py) can also reuse an evaluated study after checking the selected candidate and the exact first SDF record for every case.

All 2,772 Leyden commands completed in the Linux replay. Every run chose the same candidate as the scored study and reproduced its first SDF record byte for byte. We reused the physical checks and RMSD after verifying those matches. One query used formal charges when Gasteiger charge assignment failed. Mean elapsed time was 8.32 seconds on the 2,766 cases timed for every method and 8.33 seconds across all 2,772 cases.

## Refit the equations

The release needs no training data to run. To reproduce the comparison of scoring functions, prepare the [external corpus](../PROTOCOL.md#independent-structures-for-fitting) under `$R/corpus`. The training study computed all charge and hydrogen variants together. It therefore needs PROPKA in addition to the CPU environment. The shipped Leyden profile uses only the fixed-charge and oriented-hydrogen columns.

```bash
python -m pip install propka==3.5.1
W="$PWD/benchmarks/plumbline/weights"
X="$R/external"
M=benchmarks.plumbline.galvani
mkdir -p "$X/receptors"
python -m "$M".stage external "$R/corpus" "$X/receptors.tgz"
tar xzf "$X/receptors.tgz" -C "$X/receptors"
python -m "$M".prepare "$X/receptors" "$X/bank" --reduce "$PWD/build/reduce" --workers 16
(cd "$X/bank" && sha256sum -c seal.sha)
python -m "$M".reservoir "$X/bank" third_party/pdb2pqr/AMBER.DAT "$X/fields" --workers 16
python -m "$M".sample "$R/corpus" "$X/fields" "$W" "$X/lists" train --workers 16
python -m "$M".fit "$X/lists" "$W" "$X/equations" --threads 6
(cd "$X/equations" && sha256sum -c seal.sha)
python -m "$M".sample "$R/corpus" "$X/fields" "$W" "$X/lists" valid --workers 16
python -m "$M".holdout predict "$X/lists" "$X/holdout" "$X/equations" "$W" --workers 16
sha256sum "$X/holdout/prediction.json" > "$X/holdout.sha"
sha256sum -c "$X/holdout.sha"
python -m "$M".holdout evaluate "$X/lists" "$X/holdout" "$R/corpus" --workers 16
```

[The fitter](fit.py) estimates the changes relative to the original contact equation with a quadratic penalty. The training roster, feature order and fitted models are stored in `equations/models.json` as digests and coefficients. The external evaluator writes `holdout/geometry.jsonl`. Keep validation labels out of prediction and the public benchmark answers out of both fitting and prediction.
