# What did the screening shortlist leave out?

The archived docking shortlist contained 382 actives in 9,006 slots.
Ranking the same 180,041 validation entries by the geometric mean of two
ligand model ranks retrieved 478 actives with the same budget. Of the
171 hits in its first 1%, **45 were outside the archived 5% shortlist**.
No change to pose scoring within that shortlist could promote those 45.

This comparison covers the ligand selection stage only. We did not
dock the expanded set. The old shortlist was built before our current
assay models. Against the stronger neural model the geometric ranking
gained seven hits at 5% (95% paired protein interval −15 to +26).
Earlier experiments used the same assays. These exploratory results
do not establish a general screening advantage.

| Method | Hits at 0.1% | Hits at 1% | Hits at 5% | Protein-mean AP |
|---|---:|---:|---:|---:|
| Original shortlist order | 30 | 134 | 382 | 0.0461 |
| Linear and tree baseline | 25 | 162 | 463 | 0.0604 |
| Neural | 29 | 166 | 471 | 0.0447 |
| Previous blend | 26 | 163 | 474 | 0.0564 |
| Geometric rank | 25 | 171 | 478 | 0.0556 |
| Reciprocal rank | 26 | 171 | 475 | 0.0567 |
| Arithmetic rank | 25 | 169 | 473 | 0.0523 |
| Tanimoto ridge | 12 | 97 | 346 | 0.0643 |
| Baseline plus Tanimoto ridge | 23 | 137 | 431 | 0.0612 |

## What worked across proteins?

The geometric ranking gained 96 hits at 5% over the original shortlist
(+9 to +221). ALDH1 and VDR account for 87 of those 96. Against the
linear and tree baseline it gained 34 and lost 25 hits at 1% (net +9,
−6 to +27). ALDH1 and VDR gained six each, PKM2 gained one, and MAPK1
and PPARG lost two each. At 5% the improvement over this baseline
was 15 (−30 to +78). We retained the existing default.

## Experiments

First we fit a ridge model for each assay using similarities to at
most 512 measured actives and 512 inactives. Each class had equal
total weight. Active weights and sampling probabilities decreased
with the square root of the active count in their scaffold group.
We used the [previous training-selected fingerprint columns](SCREEN.md),
log-transformed counts and unit normalization within each view.
The similarity was the mean Tanimoto across four views. The ridge
penalty was 0.001 times the weighted covariance trace. We also tested
cosine similarity and nearest active reference. The primary blend
used two parts baseline to one part ridge after inverse-normal rank
transformation. It lost 25 hits at 1% (−61 to −2).

After observing complementary hits from the two existing models, we
compared combinations of their one-based ranks over valid entries.
Geometric ranking sorts by the product of ranks. The reciprocal control
adds reciprocal ranks after smoothing each by 0.1% of the library size,
with a minimum offset of one. Invalid entries retain their original
slots. The follow-up primary comparison was geometric versus neural at 5%.

Both sets of orders were frozen separately before joining validation
labels. This was a local CPU experiment. The nine LIT-PCBA AVE assays
cover eight proteins. Intervals use 10,000 paired protein draws with
seed 711 and keep both ESR1 assays together. They are individual
intervals without multiple-comparison correction.

## Reproduce the checks

Run `python -m benchmarks.gpu.check_retrieval` to check the [assay
counts](retrieval.csv) against the archived baseline and repeat the
paired comparisons. The private matrices and validation labels are
required to regenerate rankings. Use `fixed_dock.gpu.landmarks.fit`
with training counts, labels and scaffold IDs. Its prediction columns
are Tanimoto ridge, cosine ridge and nearest active. The function
`fixed_dock.gpu.fusion.combine` accepts two permutations of library
indices, unique compound IDs and the validity mask.
