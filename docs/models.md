# Docking models

[Trim CPU engine](../docking/refine/README.md) · [Mooring GPU engine](../docking/gpu/README.md) · [Benchmark datasets](https://github.com/slavanaprienko/docking-benchmarks/blob/main/datasets/README.md) · [Engine results](../benchmarks/leaderboard/README.md)

## Trim 0.16

Trim combines C++ molecular search with compact learned models. Its occupied-pocket path uses the coordinates and elements of a different bound molecule to guide conformer generation and rank possible placements. The box-only path uses protein–ligand chemistry and the search bounds. A query crystal pose is unnecessary for either path.

| Component | Function | Evidence |
|---|---|---|
| [Weft](../docking/refine/weft.py) | Generate up to four conditioned alternate conformers using compatible scaffold alignments, restrained force-field optimization and stereochemical checks | [Weft sampling study](../benchmarks/cpu/frontier/README.md) |
| [Quay](../docking/refine/quay.py) | Rank native candidates using learned molecular interaction and site geometry features | [External training and ranking](../benchmarks/cpu/frontier/README.md) |
| [Spinnaker](../docking/refine/spinnaker.py) | Select from 24 diverse candidates before retaining nine poses | [Shortlist experiments](../benchmarks/cpu/frontier/README.md) |
| [Ballast](../docking/refine/ballast.py) | Compare per-atom receptor interactions, neighboring atoms and competing pose contexts | [Ensemble experiments](../benchmarks/cpu/frontier/README.md) |
| [Rigging](../docking/refine/rigging.py) | Learn relative atom environments and molecular graph features across the shortlist | [Rigging experiments](../benchmarks/cpu/frontier/README.md#fresh-weft-and-rigging-integration) |
| [Fender](../docking/refine/fender.py) | Correct severe contacts and internal strain with bounded physical adjustments | [Correction and verification](../benchmarks/cpu/README.md) |

Deep uses Weft for flexible queries in occupied pockets. For queries below the four-rotor threshold, or if Weft times out at 60 seconds, it uses Spinnaker. Cruise always uses Spinnaker in occupied pockets. Both profiles use broad ranking with a numerical box. Two Ballast models and Rigging vote on the final shortlist.

### CPU inference

[Tiller](../docking/refine/tiller.py) runs the four trained neural networks with NumPy and SciPy. It verifies checkpoint hashes before reading the numerical weights, without loading their serialized Python objects. The [array index](../docking/refine/tiller.json) identifies the tensors in each checkpoint. [Parity tests](../docking/refine/test_tiller.py) compare the scores to the training implementation.

| Network | Learned scalar parameters | Role |
|---|---:|---|
| Spinnaker | 516,999 | Rerank 24 candidates for an occupied pocket |
| Ballast secondary | 296,647 | Vote on the shortlist |
| Ballast expanded | 510,215 | Vote on the shortlist |
| Rigging | 212,364 | Vote on the shortlist |
| **Total** | **1,536,225** | Four neural checkpoints |

The vote alone uses 1,019,226 neural parameters. Sprint and Scout skip these four networks. The counts above exclude the native learned pose score, fitted interaction terms and tree models. The compact Quay evaluator reads 120 trees from the same model used for training-time validation. See [checkpoint hashes](../benchmarks/weights/refinement/trim-profile.json) and [what each component contributes](../benchmarks/pareto/COMPONENTS.md).

### Training

Quay uses an initial corpus of 2,807 external cross-docks. Spinnaker uses 22,012 external cross-docks and 7,547 validation cases grouped by protein accession. The two Ballast models use 31,850 and 41,808 examples. Rigging has 212,364 neural parameters and trains on 71,367 candidate lists containing 1,085,688 poses. The selected Rigging checkpoint is epoch three, chosen with accession-held-out validation. The training corpus and benchmark endpoint exclusions are described in the [training and experiment record](../benchmarks/cpu/frontier/README.md). The expanded benchmark registration records its own training-endpoint exclusions.

### Earlier model comparisons on the 0.15 panels

Fresh native searches on the original 2,094-case roster compare the final selection strategies with the same Weft and Spinnaker configuration. Each applies Fender and counts all failures as misses.

| Selection strategy | Valid first poses |
|---|---:|
| Two Ballast models + Rigging | **931/2,094 (44.5%)** |
| Two Ballast models | 923/2,094 (44.1%) |
| Rigging | 900/2,094 (43.0%) |
| Trim 0.14 | 846/2,094 (40.4%) |

The 0.15 release configuration recovered 390/678 valid first poses on the registered additions. [Archived 0.15 results](../benchmarks/leaderboard/RELEASE.md) · [Per-case ablations and paired differences](../benchmarks/leaderboard/RESEARCH.md).

### Search coverage

Before final correction, the full saved candidate archives from the expanded evaluation already contain verified physical witnesses for 549/678 cases. This measures the existence of a candidate within 2 Å that passes all 20 physical checks. The audit is a lower bound and uses the crystallographic answer only in the evaluator.

| Added cohort | Cases with a valid candidate in full archive | Valid first poses |
|---|---:|---:|
| PoseX human | 148/162 (91.4%) | 84/162 |
| PoseX nonhuman | 257/301 (85.4%) | 222/301 |
| Wierbowski | 114/178 (64.0%) | 63/178 |
| Tide | 30/37 (81.1%) | 21/37 |

[Per-case raw archive coverage](../benchmarks/cpu/frontier/raw-joint-extension.csv) · [Original cohort raw coverage](../benchmarks/cpu/frontier/raw-joint-coverage.csv).

The research record contains additional scoring fields, alternative conformer generators and shortlist selectors. Their individual evaluation results are in [the CPU research studies](../benchmarks/cpu/frontier/README.md).

## Mooring

Mooring performs flexible candidate search on NVIDIA GPUs and applies three learned scores. Lodestar adds chemical substructure matching to the occupied-site molecule. The [GPU leaderboard](../benchmarks/leaderboard/GPU.md) compares both configurations with GNINA, Uni-Dock, SurfDock and other accelerator engines. See the [GPU implementation and checkpoint documentation](../docking/gpu/README.md).
