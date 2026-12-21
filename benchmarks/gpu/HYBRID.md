# Complementary searches and directional contacts

**Follow-up.** The improvement did not repeat on the [226-case extension](EXTENSION.md).

On 86 human cross-docks, combining two search engines from Fixed Dock
and scoring their poses together recovered **57 physically valid first
poses** without using earlier structures. The 0.9 baseline recovered 40.
This is an exploratory replay of a development panel. It requires both
searches and has no measured end-to-end speed advantage.

## Which part helped?

All counts use the supplied receptor frame, symmetry-aware RMSD below
2 Å and the same 26 conditioned physical checks on the same pose.
Preparation failures count as misses. Each cell gives first / best of nine.

| Selection rule | Unassisted cross, 86 | Assisted cross, 86 | Unassisted redock, 32 | Assisted redock, 32 |
|---|---:|---:|---:|---:|
| 0.9 alone | 40 / 63 | 44 / 68 | 15 / 25 | 19 / 29 |
| Combine by geometric coverage | 51 / 69 | 52 / 70 | 24 / 28 | 23 / 30 |
| Add Contest | 52 / 66 | 54 / 69 | 22 / 29 | 22 / 30 |
| Add directional contact scores to Contest | 57 / 66 | 58 / 71 | 22 / 29 | 23 / 30 |

The GPU-only coverage baseline recovered 48 / 62 cross and 20 / 30 self.
Each combined run takes nine repaired early neural selections and nine
repaired energy-filtered selections from one H100 search. The third list
contains nine adjusted 0.9 poses, with earlier structures only in assisted
runs. All coordinates must have identical ligand atom order and receptor
frame. Repeated poses carry votes from each list. Before selecting
representatives by [greedy coverage](PANEL.md), we scale each pose's rank
weight by the exponential of half its combined logit. We evaluate all
27 poses jointly with no index prior in Contest.

The original hybrid comparison used Contest alone. The contact term is
a follow-up on the same panel. From the 27 slots, a perfect selector
could recover 74 cross-docks unassisted or 76 assisted. Neither figure
measures top-nine performance. The conditioned endpoint excludes the
separate conformer energy ratio diagnostic, which failed for some cases.

## Training a small contact potential

The model learns 2,700 coefficients across 100 ligand–receptor atom-type
pairs, nine distance knots and three channels. The first counts contacts,
the second projects the receptor atom's directional vector along the
contact, and the third counts contacts weighted by local receptor density.
Smooth interpolation connects knots every 0.5 Å from 2 to 6 Å. Evidence
fades to zero at 6.5 Å. This is a ranking signal with no affinity units.

From 7,154 human training records, 5,995 had usable structure archives.
Excluding the development protein and chemistry flags, PoseX accessions
and graphs, and external component codes left 1,747 records before the
split. The accession split follows the H100 pilot. Remove training records
sharing component IDs, exact graphs or nonempty Murcko scaffolds with
the reserved fold. Homologous proteins can remain across folds.

Training used 1,075 complexes from 231 accessions. A listwise loss
compares the deposited pose with 24 docked alternatives, giving credit to
near-native candidates. Only the 24 docked poses enter evaluation.
On 513 historical complexes from 60 reserved accessions the radial model
picked 261 geometrically correct first poses and the full model picked
270. The primary interval for that difference included zero. With half
the log one-based archive rank subtracted, the counts rose to 322 and
341, versus 317 for the original ranking. This secondary gain over the
archive had a paired accession bootstrap interval of +1.6 to +12.1
percentage points. These are geometric redocking results.

## Reuse

Use the experimental Python API from this checkout with the GPU research
dependencies and the same receptor and ligand encoding as the search.

```python
import numpy as np
from fixed_dock.gpu.portfolio import consensus
from fixed_dock.gpu.ranking import Ranker

ranker = Ranker("benchmarks/weights/contest", device="cpu")
weights = np.load("benchmarks/weights/shells.npy")
slates = (repaired_broad, repaired_grid, adjusted_cpu)
order, gains = consensus(encoded, ligand_cif, ranker, *slates, weights=weights)
top_nine = np.concatenate(slates)[order[:9]]
```

Run `python -m benchmarks.gpu.check_hybrid` for counts and individual
95% intervals using 10,000 paired dependency-cluster draws. The
[case table](hybrid.csv) uses cold for unassisted predictions. For a
prepared bank, `python -m benchmarks.gpu.train_shells DIRECTORY` reads
bank.npz with x shaped (cases, 25, 3, 10, 10, 9), RMSD array rms shaped
(cases, 24), accession vector acc and boolean holdout mask hold. The
first element along the 25-pose axis is the deposited structure.
Raw coordinates and the training bank are separate from this checkout.

## Comparison with published predictions

In the supplied frame the unassisted top-one gain over unassisted 0.9
was +19.8 percentage points (paired interval +8.3 to +32.1). Against the
same combined lists with Contest alone the gain was +5.8 points (−2.4
to +15.1). We cannot attribute the full improvement to the learned term.

For comparison to published outputs, we reran the [legacy alignment and
physical filter](../results/precision09/aligned/README.md) on our selected
first poses. This endpoint differs from the supplied-frame counts above.
The public predictions use different inputs, models and compute budgets.
One redock has no published comparison.

| Aligned joint first pose | Cross / 86 | Redock / 31 |
|---|---:|---:|
| Fixed Dock 0.9 unassisted | 33 | 14 |
| Fixed Dock 0.9 assisted | 38 | 18 |
| Hybrid unassisted | 52 | 21 |
| Hybrid assisted | 53 | 22 |
| GNINA relaxed | 46 | 19 |
| AlphaFold 3 relaxed | 54 | 18 |
| SurfDock relaxed | 64 | 28 |

The unassisted hybrid interval against relaxed GNINA on cross-docks spans
−3.5 to +17.9 points. Against relaxed SurfDock it spans −26.7 to −1.2.
These are retrospective individual intervals, without correction for
multiple experiments. They do not establish superiority on new targets
or screening performance.

## Which proteins had training examples?

A [case-level audit](overlap.csv) compared the actual training partitions
of the two new learned components with the 118 pilot cases. Neither
component trained on a matching query or receptor PDB entry. The shell
table had zero matching accessions, ligand components or exact graph
hashes. Contest shared receptor accessions with 62 of 86 cross-docks and
24 of 32 redocks. Four cases shared ligand components and graph hashes
with Contest training, one of which had an unseen protein accession.

| Cross-docking subset | Cases | Unassisted hybrid | Unassisted 0.9 | Relaxed GNINA | Relaxed SurfDock | Relaxed AlphaFold 3 |
|---|---:|---:|---:|---:|---:|---:|
| Contest saw the accession | 62 | 37 | 23 | 36 | 51 | 39 |
| Contest did not see the accession | 24 | 15 | 10 | 10 | 13 | 15 |
| Also exclude matching components and graphs | 23 | 15 | 10 | 10 | 12 | 14 |

Counts use the aligned joint first-pose endpoint. The last two rows
are nested. The 23-case subset spans just 12 dependency clusters. Its
paired interval against relaxed SurfDock runs from −18.2 to +41.7 points.
The audit covers Contest and the shell table, leaving the 0.9 input
pipeline, external models, related proteins, similar scaffolds and prior
development exposure outside its scope. This post hoc subset cannot
establish prospective generalization. Run
`python -m benchmarks.gpu.check_overlap` to recompute the comparison.
