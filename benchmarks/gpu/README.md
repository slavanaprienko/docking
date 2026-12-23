# Historical GPU experiments

For the current CPU and GPU comparison, see [PoseX-CD Human 463 — Independent Pocket](../independent/README.md). The studies below use earlier workflows and scoring rules.

See the [released CUDA benchmark](CLI.md) and [subsequent ranking experiments](FOLLOWUP.md) for the current evidence.

The earlier [226-case extension](EXTENSION.md) found no clear first-pose advantage over 0.9.

An experimental ranker compares where each ligand atom lands across 24
poses. Graph layers share that information between bonded atoms. Three
independently initialized networks predict pose quality and atom agreement.
We average their pose logits and subtract half the natural logarithm of
the one-based archive rank. The ranking rule was fixed before evaluation.

## Does it pick a better pose?

The primary comparison changes only the ordering of the same 24 candidates.
A hit requires symmetry-aware heavy-atom RMSD below 2 Å. Intervals describe
the paired change in percentage points over 10,000 accession bootstrap samples.

| Historical cases | Accessions | First before | First after | Change (95% interval) | Best of nine before → after |
|---|---:|---:|---:|---:|---:|
| Human cross-dock development | 99 | 104/455 | 135/455 | +6.8 (+3.7 to +10.1) | 212 → 225 |
| Cross-dock validation | 46 | 350/993 | 427/993 | +7.8 (+6.1 to +10.4) | 621 → 651 |
| Redock validation | 90 | 722/1196 | 839/1196 | +9.8 (+6.7 to +13.6) | 1069 → 1094 |

On the development panel the model gained 40 first poses and lost nine.
The first network alone recovered 127, the unblended ensemble 128, and
the full candidate pool contained a hit in 242 cases. On cross-dock
validation the unblended ensemble did better than the blend (435 vs 427).
We kept the prespecified rule for all three comparisons.

The human panel starts from an earlier learned ranking. The full 0.9
search and correction pipeline has a different candidate pool. These
results establish neither an improvement over 0.9 nor physical validity
or activity enrichment. The splits exclude overlapping accessions and
exact query graphs. Related proteins and similar scaffolds may remain.

## Running the experiments

Use the optional native refiner build, benchmark dependencies and CUDA
PyTorch. Run from the repository root. The pilot used PyTorch 2.8.0+cu128.

- `python -m benchmarks.gpu.timing` runs the bundled search examples.
- `python -m benchmarks.gpu.train RUN_DIRECTORY` fits the historical pilot.
  This requires the local derived bank, which is not distributed. The
  training split contains 7,217 complexes. Validation reserves accessions
  by SHA-256 of h100-v1: followed by the accession, modulo five equal to
  zero. Training also excludes the reserved ligand codes and graphs.
  Each bank/b*.npz has a companion JSON array of case ID and accession
  pairs. The arrays contain metadata (split, cross flag, atom count,
  accession frequency), scalar (24 × atoms × 222 signed bytes), lig
  (atoms × 69), pos (24 × atoms × 3), adj (atoms × atoms), err
  (24 × atoms) and rms (24), each with a leading case dimension.
  The trainer writes weights and validation predictions under checkpoints.

## Flexible search

The separate search prototype starts from an ideal ligand and a known
pocket center. It tabulates receptor fields and optimizes translation,
orientation and rotatable bonds with a soft clash penalty. Its simple
grid energy omits angular terms and torsion strain. These timings exclude
model training and reranking. The test uses six PyTorch CPU threads versus
one H100 SXM, with identical random starts. Total time includes file
reading, typing, grid construction, optimization and coordinate transfers.
RMSD evaluation and interpreter startup are excluded.

Median seconds over three runs after training finished. The first CUDA
call took 1.433 s on 3PTB with 16 starts, slower than the CPU median.
A warm service and a one-shot command can favor different devices.

| Example | Starts | CPU | H100 | Speedup |
|---|---:|---:|---:|---:|
| 3PTB | 16 | 0.921 | 0.575 | 1.60× |
| 3PTB | 2048 | 1.274 | 0.582 | 2.19× |
| 1IEP | 16 | 2.060 | 1.188 | 1.73× |
| 1IEP | 2048 | 5.898 | 1.196 | 4.93× |
| 3HS4 | 16 | 1.755 | 0.756 | 2.32× |
| 3HS4 | 2048 | 2.465 | 0.767 | 3.21× |

The two devices agreed on which first poses and shortlists passed 2 Å in
these six settings. Their coordinates sometimes differed. With 2,048 starts
on 1IEP, the GPU recovered 1.50 Å within nine but placed a 6.26 Å pose
first. This test measures the new search in isolation, without Contest.
There is no timing comparison here against the optimized C++ release.

## Does the ranker help on the actual 0.9 shortlist?

We ran the H100-trained models locally on the nine final adjusted poses
from each 0.9 workflow. This retrospective PoseX replay leaves all coordinates
and physical checks unchanged. A hit requires RMSD below 2 Å in the supplied
frame and all 26 conditioned PoseBusters checks passing on the same pose.
Fourteen failed cross-docks and four failed redocks count as misses.

| Panel | Earlier ligands | 0.9 | Contest blend | Gains / losses | Paired change in points (95% interval) | Mean alone |
|---|---|---:|---:|---:|---:|---:|
| Cross, 638 | Yes | 312 | 329 | 33 / 16 | +2.66 (−0.48 to +6.23) | 331 |
| Cross, 638 | No | 283 | 320 | 46 / 9 | +5.80 (+3.44 to +8.88) | 324 |
| Redock, 222 | Yes | 152 | 155 | 11 / 8 | +1.35 (−2.50 to +5.29) | 152 |
| Redock, 222 | No | 134 | 150 | 23 / 7 | +7.21 (+2.68 to +11.84) | 146 |

The primary comparison used earlier ligands and remains inconclusive.
The largest supported gains came in the secondary workflows without them.
We resampled whole dependency clusters 10,000 times. The intervals are
individual estimates without a multiple-comparison adjustment. PoseX has
informed development. This replay does not evaluate the GPU search, new
targets, or virtual screening.

Run `python -m benchmarks.gpu.replay` to audit the frozen selections
against the published 0.9 tables without model weights. Output counts
are release, blend, mean alone and any of nine, followed by gains, losses
and the paired interval for the blend.

## Docking new molecules with the pilot model

The research branch includes the three trained Contest checkpoints.
Rebuild the native refiner to include the extra contact and directional
features. Use the benchmark Python dependencies and a compatible PyTorch
installation. On Linux, from the repository root, run

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_REFINER=ON
cmake --build build-gpu --target fixed-dock-rigid --parallel 6
export FIXED_DOCK_RIGID_LIBRARY="$PWD/build-gpu/libfixed-dock-rigid.so"
python -m benchmarks.gpu.live benchmarks/weights/contest --device cuda
```

For macOS use the .dylib suffix and `--device cpu`. For multiple starting
shapes add `--conformers 64`. This keeps the number of starts fixed and
allocates them in pairs across the input and additional ETKDGv3 shapes.
MMFF optimization runs when the parameters are available. Embedding and
atom feature extraction run on CPU. Search and the neural ensemble use
the requested device. The optional `return_all=True` argument to
`fixed_dock.gpu.search.search` keeps the best step of each search start
before diversity filtering for diagnosing failures.

The live test uses each deposited ligand to specify its pocket center
and evaluate symmetry-aware RMSD. It starts the search from the chemical
component dictionary geometry. These bundled examples have been used
during development and measure geometric recovery only. The model was
trained on archive poses, so applying it to grid-search outputs tests
a change in the source of the proposals.

For the 0.9 replay, the integrated feature extractor reproduced the
archived scalar, position, ligand and adjacency arrays exactly on both
sets of nine adjusted poses for all 842 prepared cases. The pocket crop
in that comparison used the union of the two slates.

### Scoring before pruning

Pass `--conformers 64 --broad` to score the lowest-energy step from
every start before discarding any for grid rank. We shuffle candidates
twice into groups of at most 24 poses, average each pose's ensemble
logits across rounds, and greedily retain up to 24 poses separated by
at least 1 Å of direct heavy-atom RMSD. The final Contest comparison
uses this order as its prior. In broad mode the initial columns of the
live report describe the first selection stage. Without that flag they
describe grid order.

The motivation came from 3MXF. With 2,048 starts from the original
ligand shape, even the closest of the 2,048 retained minima was 3.34 Å
from the reference. With added conformers, eight fell below 2 Å, yet
the best grid rank among those eight was 45. The broad method selected
a 1.22 Å pose first. This example directly informed the design.

[Local CPU smoke test](live_cpu.csv), 2,048 starts and seed 17, RMSD in Å.
The single-shape run recovered 5/9 first poses by grid energy and 8/9
after Contest. With additional conformers, Contest recovered 7/9 first
poses after grid pruning and 8/9 with broad selection. Broad selection
recovered all nine within its top nine, but lost the first pose on 1R1H.
The table records the original sequential scoring run. The batched
implementation passed a per-slate parity test and reproduced the 3MXF
selection on the saved pool. A full GPU comparison remains pending.

[H100 paired trial on 118 human PoseX cases](PANEL.md)

[Assay-specific screening results and training instructions](SCREEN.md)

[Combined CPU and GPU search with directional contact scoring](HYBRID.md)

[Contact scoring on 409 archived cross-docks](TRANSFER.md)

[Paired search with contact guidance](GUIDANCE.md)

[Pairwise decision trees and neural scoring on saved poses](CONTRAST.md)

See the [virtual screening experiment](ACTIVITY.md) for results on nine assays.

The [larger classifier](VERIFIER.md) and [multi-receptor experiment](RECEPTORS.md) test independent scoring and agreement across structures.

The [interface model](INTERFACE.md) adds explicit protein atom messages and predicts pose corrections.

The [matched augmentation experiment](SHIFT.md) evaluates two larger models and their translation gradients.

The [winter temporal panel](winter/README.md) reserves recent structures for a future frozen comparison.

The [width comparison](WIDTH.md) tests six larger networks with the same input features and objective.
The [spatial attention study](SPATIAL.md) adds direct interactions between ligand atoms within each pose.
The [expanded training experiment](EXTRA.md) tests 135,806 additional search poses.
The [single-hit study](SINGLE.md) tests whether training can help recognize a lone correct pose.
The [contact calibration study](GATE.md) compares learned corrections with keeping the first pose and filling the shortlist by contact score.

The [GPU screening test](RIGID_SCREEN.md) measures the effect of rigid docking on the first 1% of a ligand-ranked library across nine assays.
The [flexible screening comparison](FLEX_SCREEN.md) repeats the test with optimized ligand torsions.
The [strain analysis](STRAIN.md) checks whether internal energy can guide the choice between rigid and flexible results.
