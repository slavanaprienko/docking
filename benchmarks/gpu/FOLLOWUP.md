# How much accuracy did the new search recover?

The 0.10 release made docking available on CUDA. Subsequent experiments
changed the way we select poses. The largest improvement came from
scoring candidates before discarding them. These experimental methods
are separate from the downloadable 0.10 command.

## The released command

We ran the actual CUDA command twice on each prepared case in the
[historical pilot](CLI.md). The default recovered a physically valid
first pose in 31 of 86 cross-docks. Adding `--diverse-conformers` raised
that count to 35. CPU precision recovered 40. The corresponding top-nine
counts were 46, 52 and 63. The results favor CPU precision for a shortlist
on this panel.

## What happened after 0.10?

We ran the larger [development panel](EXTENSION.md) again, using the
same cases and a new search. The H100 generated 256 candidate poses per
case. For each starting shape and set of bond angles, it compared 64
rigid placements before optimization. We then tried three ways to rank
the same candidates.

| Method | Cross-docking first / nine of 157 | Redocking first / nine of 69 |
|---|---:|---:|
| Energy filter followed by neural ranking | 44 / 73 | 39 / 54 |
| Neural ranking of all candidates | 48 / 89 | 34 / 57 |
| Neural ranking with nearby poses voting | 50 / 95 | 40 / 58 |
| CPU precision without earlier ligands | 62 / 99 | 42 / 59 |
| CPU and GPU lists ranked together | 67 / 106 | 46 / 62 |

A hit required symmetry-aware heavy-atom RMSD below 2 Å in the supplied
frame and all 26 physical checks on the same pose. Missing preparations
counted as misses. The energy filter retained up to 24 distinct poses
before neural ranking. Full scoring compared all 256 poses twice in
shuffled groups. Voting gave each trajectory a weight based on its score
and credited candidates for nearby poses within the same pocket.

Voting gained 23 successful cross-docking shortlists and lost one against
energy filtering (+14.0 percentage points, 95% interval +5.1 to +22.5).
This was a secondary outcome. The primary first-pose change was smaller
and uncertain (+3.8 points, −3.6 to +11.8).

We also combined the CPU and voting lists with a neural network, a
decision-tree model and a directional contact score. This recovered
five more first poses than CPU precision alone (+3.2 points, −1.2 to
+9.4). Across the 16 cases where only the GPU list contained a hit,
the combination kept 11 in nine and selected none first. Recognizing
these poses remains an open problem.

## How does that compare with other engines?

The following **separate** exploratory comparison uses [local protein
alignment and the historical physical checks](../results/precision09/aligned/README.md).
It scores the first pose only. The earlier hybrid and the new combined
ranker used different search and ranking procedures. Neither is the
released CUDA command.

| Aligned, physically valid first poses | Cross of 157 | Redock of 69 |
|---|---:|---:|
| CPU precision without earlier ligands | 58 | 39 |
| [Earlier experimental hybrid](EXTENSION.md) | 55 | 42 |
| New combined ranker | 64 | 41 |
| Published GNINA after relaxation | 53 | 49 |
| Published SurfDock after relaxation | 95 | 47 |
| Published AlphaFold 3 after relaxation | 91 | 38 |

The methods had [different pocket information](../results/posex-inputs/README.md)
and compute budgets. Published scores come from archived predictions.
The extension contains only seven cross-docking dependency groups.
The paired intervals use 10,000 resamples of those groups and do not
account for repeated experimentation. Only a fresh evaluation can
establish how much of this improvement carries over to new targets.
Running both searches adds work. We have no matched speedup result.

## Check the numbers

Run from the source checkout with the Python requirements installed.

```sh
python -m benchmarks.gpu.check_cli
python -m benchmarks.gpu.check_followup
python -m benchmarks.gpu.check_duet
python -m benchmarks.gpu.check_duet_aligned
```

These scripts audit the saved [GPU outcomes](vote_extension.csv),
[combined list indices](duet.csv) and [aligned outcomes](duet_aligned.csv).
Combined indices 0–8 select CPU poses and 9–17 select GPU poses.
The scripts check outcomes and pose identities using the stored records.
The research implementations and full prediction archives remain local.
