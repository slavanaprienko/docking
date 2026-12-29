# Docking models

[Trim CPU engine](../docking/refine/README.md) · [Mooring GPU engine](../docking/gpu/README.md) · [Benchmark results](../benchmarks/trim/COMPARISON.md) · [Reproduce the comparison](../benchmarks/trim/README.md)

## Saros

[Saros](../research/armillary/METHODS.md) accepts the same receptor, query conformer and numerical box as Truss. It runs up to 18 searches, varying the initial conformer and random seed. Three scoring rules vote on the orientation of the ligand. A final coordinate adjustment combines nearby alternatives while preserving the ligand's bond lengths. Saros runs on one CPU thread.

The [model file](../docking/saros/model.json) contains 3,989 fitted values. The 999 Truss coefficients are included in that count. Another 1,944 describe how contacts change when the ligand moves. The three scoring rules use 330, 358 and 358 values. All searches share the same weights. [Component comparisons](../research/armillary/README.md) · [Run Saros](workflows.md#saros-cpu-docking)

## Truss

[Truss](../research/keystone/README.md) keeps up to 960 candidates from six CPU searches in a numerical box. It ranks contacts, surface coverage, directional polar interactions and the cost of accommodating each pose in the receptor. It then adjusts the ligand coordinates and compares up to five refined poses.

The [model file](../docking/keystone/truss.json) contains 609 scoring coefficients, 306 for coordinate refinement and 84 for a logistic comparison between orientations. The selector estimates a relative preference. Its output has no interpretation as a calibrated probability of binding. [Training comparisons](../research/keystone/LITERATURE.md) · [Evaluation](../research/keystone/external/README.md)

## Jade

Jade predicts one pose in a known search box. It starts two independent searches from the same conformer and retains up to 96 poses from one and 192 from the other. The receptor stays rigid. A linear model with 373 fitted coefficients scores the poses. Jade compares the 48 highest-scoring candidates, selects a neighborhood of similar poses and estimates a consensus orientation. A second model with 306 fitted coefficients adjusts the pose. Geometric constraints limit clashes.

The [method](../research/rapids/METHODS.md) explains the measurements and motion coordinates. The [fit](../docking/rapids/jade.json) contains the named coefficients. [Training comparisons](../research/rapids/TRAINING.md) measure what changed when we varied search, ranking and correction. [Headwaters](../research/rapids/README.md) reports validation and the one-time release test.

## Plumbline

Plumbline ranks poses with a weighted sum of contact, surface and geometry measurements. The fitted equation and the coordinate adjustments use no decision trees or neural networks. The native search supplies the candidates. The model can combine evidence from neighboring poses before it selects the winner.

| Question | Where to look |
|---|---|
| Which coefficients selected a pose? | [Run with `--explain`](workflows.md#plumbline-cpu-docking) |
| What counts toward the parameter budget? | [Equations, motion and settings](../benchmarks/plumbline/ARCHITECTURE.md#what-counts-toward-the-limit) |
| How much comes from fitting? | [Comparisons on the same coordinates](../benchmarks/plumbline/VALIDATION.md#physics-and-fitting) |
| What data entered each fit? | [Training protocol](../benchmarks/plumbline/PROTOCOL.md#independent-structures-for-fitting) and [fit records](../benchmarks/plumbline/weights/) |

## Trim

The C++ search proposes ligand conformations and placements in a known binding pocket. A learned native score ranks the candidate poses. Sprint uses that ranking with an optional adjustment for a reference ligand. The other profiles rescore candidates and compare competing poses. All four use [Fender](../docking/refine/fender.py) by default to repair severe clashes and internal strain.

### Box-only ranking

[Passage](../docking/refine/passage.py) uses the receptor, query conformer and search box. A reference ligand can supply the numerical bounds, but its atomic coordinates and elements never enter this ranking path. The models see up to 24 candidates together.

| Model | Size | Function |
|---|---:|---|
| [Sounder](../docking/refine/sounder.py) | 270 trees | Compare interactions, molecular geometry and support for each placement across alternative poses |
| [Gannet](../docking/refine/gannet.py) | 167,389 neural parameters | Predict the quality of the placement from the molecular graph, atom environments and competing poses |
| [Helm](../docking/refine/helm.py) | 54,185 neural parameters | Predict local motions that can be applied through rigid-body moves and allowed torsions |

Scout combines Sounder and Gannet. Cruise and Deep also use both Ballast networks, Rigging and Helm. The neural networks in the vote score the geometry after Helm’s correction. The vote uses coefficients fitted on external validation accessions. [Crosswind](../docking/refine/crosswind.py) gives additional support to poses that agree after accounting for symmetry. It discounts near-duplicates to limit the effect of repeated samples.

The [training report](../benchmarks/box/README.md) includes the accession split, structures held out of fitting, candidate counts, validation results, hyperparameters and export checks. The [audit](../benchmarks/box/audit.py) checks the saved numeric models against their training records.

### Reference-guided ranking

[Rosette](../docking/refine/rosette.py) and [Quay](../docking/refine/quay.py) use the positions and elements of the reference ligand’s heavy atoms alongside protein–ligand interactions. Deep can also use [Weft](../docking/refine/weft.py) to generate up to four additional conformers for queries with at least four rotatable bonds. If conformer generation times out at 60 seconds or the query has fewer rotatable bonds, Deep uses Spinnaker. Cruise uses Spinnaker whenever it has a reference ligand.

| Network | Learned parameters | Role |
|---|---:|---|
| [Spinnaker](../docking/refine/spinnaker.py) | 516,999 | Rerank 24 candidates in a pocket with a reference ligand |
| [Ballast secondary](../docking/refine/ballast.py) | 296,647 | Score the shortlist using local contacts and the other candidates |
| [Ballast expanded](../docking/refine/ballast.py) | 510,215 | Provide a second set of predictions from a larger training run |
| [Rigging](../docking/refine/rigging.py) | 212,364 | Compare per-atom receptor contacts and covalent neighborhoods |

The last three networks contribute to both input modes. Together they have 1,019,226 learned parameters. With Spinnaker, the reference-guided path can use 1,536,225. The box-only path with Gannet and Helm uses 1,240,800. These counts exclude the native score, decision trees, fitted interaction coefficients and local adjustment models.

Quay uses an initial corpus of 2,807 external cross-docks. Spinnaker uses 22,012 external cross-docks and 7,547 validation cases grouped by protein accession. The two Ballast models use 31,850 and 41,808 examples. Rigging trains on 71,367 candidate lists containing 1,085,688 poses. The selected checkpoint is epoch three, chosen with accession-held-out validation. See the [training and experiment record](../benchmarks/cpu/frontier/README.md) for the splits and benchmark exclusions.

### CPU inference

All four profiles run with the [CPU requirements](../benchmarks/requirements-cpu.txt). [Tiller](../docking/refine/tiller.py) evaluates the original four neural networks with NumPy and SciPy. It verifies [checkpoint hashes](../benchmarks/weights/refinement/trim-profile.json) and reads numerical arrays using a [tensor index](../docking/refine/tiller.json). [Parity tests](../docking/refine/test_tiller.py) compare scores with the training implementation. The compact Quay evaluator reads 120 trees. The new box-only models load arrays from NPZ files with pickled objects disabled.

## Mooring

Mooring performs flexible candidate search on NVIDIA GPUs and applies three learned scores. Lodestar adds chemical substructure matching to the reference ligand. The [GPU leaderboard](../benchmarks/leaderboard/GPU.md) compares both configurations with GNINA, Uni-Dock, SurfDock and other GPU engines. See the [GPU implementation and checkpoint documentation](../docking/gpu/README.md).
