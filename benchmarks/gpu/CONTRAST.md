# Can decision trees complement the neural pose ranker?

The primary cross-docking test was negative. On 993 historical queries,
the mixed ranker promoted 63 hits to first place and lost 78 relative to
the three-network ensemble. The difference was −1.5 percentage points
(95% paired accession interval −5.5 to +0.6). We kept the neural model
as the default.

## Same 24 candidates, different order

| Method | Cross first / nine, 993 | Redock first / nine, 1,196 |
|---|---:|---:|
| Contest | 435 / 642 | 792 / 1,075 |
| Trees | 368 / 619 | 757 / 1,046 |
| Equal blend | 420 / 637 | 834 / 1,083 |
| Contest plus archive order | 427 / 651 | 839 / 1,094 |
| Blend plus archive order | 406 / 650 | 818 / 1,088 |

A hit here means symmetry-aware RMSD below 2 Å. The ensemble improved
unadjusted redocking but fell short of Contest with the archive prior.
In 500 cross-docks either the network or the trees picked a correct
first pose. That figure assumes a perfect choice between them.

The 180-tree LightGBM ranker used the [H100 pilot split](README.md)
with 7,217 training complexes. Training shuffled each slate to prevent
tie breaking by archive position. We used graded relevance with cutoffs
at 1, 2, 3 and 4 Å, twice the weight on cross-docks and inverse square
root weighting by accession frequency. Each of 222 contact channels
contributes the mean, maximum and minimum atom-level difference from
the same atom's average across all poses. A fourth feature measures
agreement of the contact advantage with spatial support for the atom.
Eight summary features describe support within the slate at two scales.
The blend averages the two scores after matching their within-slate
mean and standard deviation. The optional archive prior subtracts half
the logarithm of the one-based rank.

The 46 cross-dock and 90 redock accessions were held out from fitting.
Results on this split informed previous work. These are retrospective
comparisons with individual 95% intervals over 10,000 paired draws.

## Transfer to repaired shortlists

This secondary study holds the H100 and 0.9 poses, shell table, selection
rule and repair fixed. The blend replaces only the Contest logit in the
unassisted [hybrid](HYBRID.md). Each entry gives valid first / nine
in the supplied frame with the original 26 conditioned physical checks.
All four missing preparations count as misses.

| Panel | Original hybrid | With trees |
|---|---:|---:|
| Extension cross, 157 | 60 / 100 | 65 / 102 |
| Extension redock, 69 | 45 / 63 | 48 / 63 |
| Pilot cross, 86 | 57 / 66 | 60 / 68 |
| Pilot redock, 32 | 22 / 29 | 22 / 29 |

The blend gained five first poses and lost none in the extension
cross-docks (+3.2 points, interval +0.9 to +5.0), and gained three
with no losses in the pilot. The extension has only seven dependency
groups, and the pilot and extension can share proteins. The gains are
relative to the original hybrid. Neither panel is a fresh blind test.

## Aligned predictions

We repeated the separate [aligned evaluation](EXTENSION.md) on both
versions for all 72 cases where first coordinates changed, keeping the
archived result for identical coordinates. One pilot redock lacks a
published comparison. The extension first-pose count rose from 55 to
61 of 157 cross-docks (+3.8 points, individual 95% interval +0.9 to
+5.6) and 42 to 44 of 69 redocks. The pilot rose from 52 to 55 of
86 cross-docks and stayed at 21 of 31 redocks.

On extension cross-docks the paired interval versus unassisted 0.9
(58 hits) was −3.7 to +7.5 points. Relaxed GNINA had 53 hits and
relaxed SurfDock had 95. These models used different inputs and
resources. The secondary gains do not establish general superiority.

## Replay

Use `python -m benchmarks.gpu.check_contrast` with the archived
[validation flags](contrast_history.csv) and [GPU replay](contrast_replay.csv).
With LightGBM 4.6.0 installed, append
`--contrast benchmarks/weights/contrast.txt` to the
[hybrid replay command](EXTENSION.md#reproduce). The replay matched
all selected coordinates on 14 evenly spaced prepared extension cases.
To train from the original derived Contest bank run
`python -m benchmarks.gpu.train_contrast NEW_DIRECTORY --prepare-from BANK`.
That private bank is separate from the repository. Training and scoring
of the tree model run locally on CPU.

The [candidate audit](PARTIAL.md) measures the contribution of each search and tests partial atom agreement.
