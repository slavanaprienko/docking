# Does early neural selection beat grid filtering?

On a retrospective human PoseX panel of 86 cross-docks, scoring the full
pool improved first-pose geometry from 42 to 46 hits, but **both methods
delivered 41 physically valid first poses**. Broad selection gained 11 cases
and lost 11. Twelve of its first poses failed the protein distance check,
compared with three under grid filtering. The next question is whether
repairing close contacts can preserve the extra geometric hits.

## Same receptor frame and identical input preparation

| Method | Cross first / nine, 86 | Redock first / nine, 32 |
|---|---:|---:|
| Grid filtering then Contest | 41 / 54 | 18 / 25 |
| Early Contest then Contest | 41 / 56 | 20 / 28 |

Both arms ran the same 2,048 starts with 60 optimization steps, seed 17,
a 20 Å cube around the supplied center, and the independent input plus
up to 64 additional ETKDGv3 shapes. Grid filtering uses energy order.
Early selection compares all surviving minima twice in shuffled groups.
Both take up to 24 diverse candidates into the final ensemble comparison.
No earlier co-crystals or post-search relaxation were used. Preparation
failures count as misses. A hit requires symmetry-aware RMSD below 2 Å and
all 26 conditioned physical checks on the same pose. The fixed-frame
evaluator reproduced the archived 0.9 unassisted first-pose RMSD and
validity for all 115 prepared cases.

On the 77 cross-docks with a completed Vina run, early Contest recovered
35 valid first poses versus 29 for Vina. The paired difference was +7.8
percentage points (95% interval −9.1 to +24.7). Against unassisted 0.9 on
all 86 cases it recovered 41 versus 40 (−12.8 to +15.5 points).

## Comparison with published first poses

This separate endpoint uses the [PoseX alignment procedure and historical
physical filter](../results/precision09/aligned/README.md). Each cell gives
the number passing aligned geometry alone (≤2 Å) followed by the number
also passing physical checks. The published table omits self-8UCC_WFQ.

| Method | Cross, 86 | Redock, 31 |
|---|---:|---:|
| Fixed Dock 0.9 unassisted | 34 / 33 | 14 / 14 |
| Fixed Dock 0.9 assisted | 40 / 38 | 18 / 18 |
| GPU grid filtering | 39 / 36 | 17 / 16 |
| GPU early Contest | 44 / 38 | 21 / 18 |
| GNINA | 47 / 44 | 19 / 17 |
| GNINA after relaxation | 47 / 46 | 20 / 19 |
| SurfDock | 65 / 34 | 29 / 19 |
| SurfDock after relaxation | 67 / 64 | 29 / 28 |

For joint cross-dock recovery the paired early Contest difference was
−7.0 points versus GNINA (−21.4 to +7.1) and −30.2 points versus relaxed
SurfDock (−43.0 to −17.4). The comparisons use 10,000 paired bootstrap
draws of dependency clusters. These are individual intervals. We used
archived public predictions with [different inputs](../results/posex-inputs/README.md)
and compute. Uni-Dock has no matched column. PoseX informed previous
development. These results do not estimate prospective screening accuracy.

## Cost and reproducibility

The median time for early Contest was 3.115 seconds per prepared case
(mean 3.183) on one H100 SXM. This sums reading prepared inputs, conformer
generation, typing, search, transfers, CPU features and early and final
ranking. It excludes initial format conversion, model loading, output
writing and evaluation. Up to four processes shared the GPU. Individual
case latency cannot be used as library throughput or as a matched speed
comparison to other engines.

Run `python -m benchmarks.gpu.check_panel` to reconstruct the roster
and audit counts from the [fixed-frame](pilot_paired.csv) and
[aligned](pilot_aligned.csv) records. In the fixed-frame table x marks
a skipped physical check on a geometric miss outside first place.
The roster takes the first two IDs per cross-docking reference receptor
group in SHA-256 order of `broad-v1/` plus case ID. For redocking it
takes the first ID per group and then the first 32 in the same order.
Two cross-docks and one redock failed shared preparation.

`python -m benchmarks.gpu.panel INPUTS OUTPUTS` generates predictions.
INPUTS contains cases.json mapping case ID to null for a failed preparation
or to an object with center (three coordinates in Å), ligand and receptor
(SHA-256 hex digests of the prepared CCD and mmCIF files). Each input file
is named by its digest followed by .cif. Use a fresh output directory per
experiment. No reference coordinates are required by this command.

## Restrained clash repair

We kept the rankings fixed and ran 60 iterations of heavy-atom clash
relief on both sets of nine predictions from the H100, using CPU PyTorch.
The primary comparison uses the broad arm. The correction optimizes rigid
motion and rotatable bonds against soft repulsion plus a displacement
penalty. It rejects iterates that move any atom more than 1.2 Å. It does
not model full molecular mechanics or move receptor atoms.

| Broad selection | First before | First after | Paired change in points, 95% interval |
|---|---:|---:|---:|
| Cross, supplied frame, 86 | 41 | 43 | +2.3 (0.0 to +6.0) |
| Redock, supplied frame, 32 | 20 | 21 | +3.1 (0.0 to +9.4) |
| Cross, aligned, 86 | 38 | 41 | +3.5 (0.0 to +8.0) |
| Redock, aligned, 31 | 18 | 19 | +3.2 (0.0 to +9.7) |

The fixed-frame first poses that passed the physical filter rose from
71 to 78 among 86 cross-docks. Geometric first hits stayed at 46 and joint
top-nine hits stayed at 56. All previous joint first hits survived. The
intervals include zero. This analysis revisits the pilot that motivated
the change. The separate energy ratio diagnostic failed for some molecules
and is outside the 26-check endpoint. The [case results](repair.csv) can
be summarized with the same check_panel command.

Use `--repair` in benchmarks.gpu.live to apply the correction after
selection. The energy and ranking scores describe the original poses.

## Repeated pocket timing

`python -m benchmarks.gpu.cache_timing INPUTS` uses the first ligand of
the 7PRM pair to populate a PocketGrid, then measures the other ligand
three times per condition at the same pocket center. The CPU test uses
four PyTorch threads, 2,048 starts, 64 additional conformers, early
selection and restrained repair. It includes preparation, search, ranking
and repair, excluding model loading and the initial cache warm-up.

| Path | Seconds, three runs | Median |
|---|---|---:|
| Rebuild fields, one feature worker | 7.453, 7.468, 7.530 | 7.468 |
| Reuse fields, four feature workers | 5.948, 5.114, 4.893 | 5.114 |

The median speedup was 1.46× for this one repeated ligand. All three
pairs had identical energies, poses, scores and ranked indices. This
compares two CPU configurations of the experimental PyTorch backend.
It provides no estimate of GPU or whole-library throughput.

For library screening, create one `fixed_dock.gpu.search.PocketGrid()`
per worker and pass it as `cache` to `dock` along with `workers=4`.
The cache retains only one pocket. Receptor properties, metal roles,
grid center, spacing, radius, precision and device must match for reuse.

## H100 search and full pipeline timings

On seven cases from the pilot, the accelerated pipeline took **16.03 s**
versus **26.23 s** for the original path. All 63 selected pose IDs and
all returned coordinates after repair matched exactly. Both runs include
input reading, 64 attempted extra conformers, 2,048 independent starts,
60 optimizer steps, early Contest selection, final scoring and repair of
nine poses. They exclude initial input conversion, model loading, output
file writing and evaluation. This is a small warm timing test on one H100
SXM. It does not measure library throughput or compare competing engines.

| Stage, mean seconds per case | Baseline | Accelerated |
|---|---:|---:|
| Input and preparation | 1.243 | 1.230 |
| Search | 0.445 | 0.232 |
| Feature extraction and ranking | 1.710 | 0.496 |
| Repair | 0.348 | 0.333 |
| Total | 3.747 | 2.290 |

The accelerated arm used six CPU feature workers instead of one, CUDA
graph replay of the optimizer step and atom-specific grid sampling. We
did not cache receptor fields between cases. We used every 19th case in
the sorted list of 115 successful preparations, starting with the first.
One warm-up preceded the seven pairs. Execution order alternated.
[Per-case results](full_h100.csv) come from
`python -m benchmarks.gpu.full_timing INPUTS`.

A separate [search-only ablation](search_h100.csv) used three runs per
case and mode. Mean times were 455 ms for eager PyTorch, 448 ms for
atom-specific interpolation, 238 ms for graph replay, 233 ms for both,
and 158 ms for both with an already populated grid cache. All 2,048
energies and coordinate arrays per run matched the eager result. Graph
capture time was included. The cached condition deliberately repeats a
pocket and ligand, so it represents a warm-cache scenario.
Use `python -m benchmarks.gpu.search_timing INPUTS` for this experiment.

The experimental Python API accepts `cuda_graph=True` on CUDA. The live
demo takes `--cuda-graph --workers 6 --broad --repair --conformers 64`.
The demo repairs every retained pose, whereas the paired timing script
repairs only the first nine.

## Combining both shortlists

The two selectors found different usable poses in the same H100 searches.
After repair, each recovered 56 of 86 cross-docks in nine choices. Together
they covered 68 in up to 18 choices. That is an upper bound on reordering
these lists alone. We did not save all 2,048 poses.

We tested a way to compress both lists into nine choices. Each list gets
equal weight and a pose's weight halves every three ranks. Shared search
IDs accumulate weight. Each step picks the pose with greatest additional
coverage of the weighted pool, using a Gaussian kernel of width 1 Å on
atom-ordered RMSD before repair. No reference coordinates enter selection.
Evaluation uses the original symmetry-aware fixed-frame criterion and
counts every preparation failure as a miss.

| Method | Cross first / nine, 86 | Redock first / nine, 32 |
|---|---:|---:|
| 0.9 unassisted | 40 / 63 | 15 / 25 |
| 0.9 with earlier structures | 44 / 68 | 19 / 29 |
| Repaired broad | 43 / 56 | 21 / 28 |
| Alternate lists, broad first | 43 / 62 | 21 / 29 |
| Greedy coverage | 48 / 62 | 20 / 30 |

The cross-dock first-pose gain over unassisted 0.9 was 9.3 percentage
points (95% paired cluster interval −4.7 to +23.3). The top-nine change
was −1.2 points (−12.5 to +10.5). The 32 redocks improved by five hits
at nine (+3.1 to +28.1 points for the interval). These are exploratory,
individual intervals on a reused panel. The experiment followed inspection
of the union counts. It cannot establish a general advantage.

Run `python -m benchmarks.gpu.check_portfolio` to compare the
[case results](portfolio.csv) to the release and verify the repaired
control. The table replays saved H100 predictions with archived CPU
repairs. With both private pilot directories, regenerate it using
`python -m benchmarks.gpu.portfolio ORIGINAL REPAIRED`. For fresh inputs,
the experimental dock function accepts `coverage=True, repair=True`
and the live demo accepts `--coverage --repair --conformers 64`.
The live mode returns up to nine poses with marginal coverage gains as
scores. It has passed a CPU smoke test. End-to-end CUDA timing and parity
with the archived replay remain unverified.
