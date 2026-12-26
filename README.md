# Docking

Predict how a small molecule binds in a known protein pocket. If you know the coordinates of the pocket, give the engine a receptor, a query ligand and a search box. If you have a co-crystal structure with a different ligand bound there, you can also use that **reference ligand** to guide the search.

**Docking 0.18 adds [Plumbline](benchmarks/plumbline/README.md), a CPU engine that uses only the box to locate the pocket.** Its most accurate profile, Lanyard, recovered **1,209 valid first poses in 2,772 cases (43.6%)**, compared with **1,063 (38.3%) for GNINA default**. Lanyard has 949 fitted coefficients and 20 settings. It uses no neural networks or decision trees.

[Download 0.18.0](https://github.com/slavanaprienko/docking/releases/tag/v0.18.0) · [Run an example](#install-and-run) · [Interactive CPU results](https://github.com/slavanaprienko/docking/releases/download/v0.18.0/docking-0.18.0-cpu.html) · [Results CSV](https://github.com/slavanaprienko/docking/releases/download/v0.18.0/docking-0.18.0-cpu.csv) · [Research guide](#research-guide)

## How well can we dock with just a box?

For each case, all engines started with the same receptor, query conformer and box. A **valid first pose** must be within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and pass all 20 PoseBusters checks. Both conditions apply to the same pose. We scored the first output before any separate relaxation and counted failures as misses.

<!-- timing -->

| Box-only CPU method | Valid first poses | Recovery | Mean s | Median s | AMD EPYC |
|---|---:|---:|---:|---:|---:|
| Plumbline Lanyard | 1,209 | 43.6% | 7.95 | 7.58 | 7713 |
| Plumbline Lugwall | 1,190 | 42.9% | 7.68 | 7.35 | 7713 |
| Trim Deep | 1,088 | 39.2% | 3.44 | 3.38 | 9654 |
| GNINA default | 1,063 | 38.3% | 52.78 | 45.41 | 9575F |
| Trim Cruise | 1,060 | 38.2% | 2.10 | 2.02 | 9654 |
| Plumbline Shoal | 976 | 35.2% | 3.58 | 3.48 | 7713 |
| GNINA fast | 976 | 35.2% | 36.63 | 29.05 | 9575F |
| Plumbline Sprit | 971 | 35.0% | 4.92 | 4.51 | 7713 |
| Trim Scout | 901 | 32.5% | 1.72 | 1.65 | 9654 |
| smina | 675 | 24.4% | 43.26 | 30.58 | 9575F |
| AutoDock Vina | 665 | 24.0% | 53.18 | 29.40 | 9575F |
| QuickVina 2 | 644 | 23.2% | 22.13 | 18.91 | 9575F |
| Trim Sprint | 439 | 15.8% | 1.21 | 1.15 | 9654 |

<!-- /timing -->

Each command used one CPU thread. The clock includes startup, internal preparation, search, ranking and writing the poses. It excludes external input conversion and evaluation. We timed the 2,766 cases that reached the timer for every program. All 2,772 count toward accuracy. Plumbline and Trim ran 16 commands concurrently, the external engines 32. The last column identifies the processor. Hardware and load differed, so the times describe the runs we measured. [Timing protocol](benchmarks/plumbline/README.md#how-we-measured-performance)

**Where the advantage came from.** Lanyard placed 1,239 first poses within 2 Å, compared with GNINA’s 1,131. The physical checks rejected 30 of those Lanyard poses and 68 of GNINA’s. That accounts for the 146 extra successes. At the tighter cutoff of 1 Å with the same checks, they were nearly tied at 371 and 370.

The table shows selected Plumbline profiles and the four standard Trim profiles. The [complete CPU results](benchmarks/plumbline/RESULTS.md) cover all 41 measured Plumbline configurations. The [interactive comparison](https://github.com/slavanaprienko/docking/releases/download/v0.18.0/docking-0.18.0-cpu.html) runs offline in a browser. Choose a benchmark, compare two profiles and see how many cases each recovered that the other missed.

## Which engine should I use?

| What you have or want to learn | Where to start |
|---|---|
| One query, a box and a CPU | `./bin/docking plumbline lanyard` for the highest observed box-only recovery |
| An equation small enough to inspect term by term | `./bin/docking plumbline sprit` for 100 parameters, or `lugwall` for 498. Add `--explain` to inspect a decision. |
| A ligand library and a box | `./bin/docking cpu --profile cruise` for Trim’s library workflow |
| A reference ligand in the receptor’s coordinate frame | `./bin/docking cpu --profile deep --site reference.sdf` for reference-guided Trim |
| A known site and an NVIDIA GPU | `./bin/docking gpu` for Mooring, optionally with `--lodestar` |
| Several receptor structures, measured binders or assay controls | [Compare receptor states](docs/preparation.md#compare-receptor-states) and [qualify a screening campaign](docs/workflows.md#fit-and-qualify-a-pocket-campaign) |

## Install and run

Download the complete package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.18.0/docking-0.18.0-Linux-x86_64.tar.gz) or [macOS on Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.18.0/docking-0.18.0-Darwin-arm64.tar.gz). [Verify and unpack the archive or build from source](docs/installation.md). Then run these commands in the package directory. Both CPU engines use the same Python environment.

```sh
python3.12 -m venv build/.venv
. build/.venv/bin/activate
python -m pip install -r benchmarks/requirements-cpu.txt
./bin/docking --version
```

### Dock one ligand and inspect the decision

The example places benzamidine in a 20 Å box in trypsin. The receptor and a separate ligand definition are included. This is an installation check.

```sh
./bin/docking plumbline lanyard \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/lanyard.sdf --explain > build/decision.json
```

Open `build/lanyard.sdf` in a molecular viewer alongside `benchmarks/structures/3PTB.cif`. The SDF contains up to nine poses in rank order. To write just the winner, use `--modes 1` and a fresh output path.

`build/decision.json` records the search settings, candidate count, selected indices and parameter count. The explanation compares the winner with its strongest rival before voting. Print the five terms that contributed most to the score difference.

```sh
python - <<'PY'
import json
with open("build/decision.json") as stream:
    decision = json.load(stream)["explanation"]
print(decision["gap"])
for term in decision["terms"][:5]:
    print(term["name"], term["difference"])
PY
```

For your own query, use a PDB or mmCIF receptor and a single ligand, for example one SMILES record or one molecule in an SDF. The three values after `--center` are Cartesian coordinates in the receptor frame. The three values after `--size` are the full edge lengths in ångströms. Use a starting conformer prepared independently of the experimental pose you want to predict.

### Dock a library with Trim

Trim handles multiple ligands in a single run. The example uses the co-crystallized benzamidine in trypsin as the reference ligand. That molecule also appears among the six example queries.

```sh
./bin/docking cpu --profile cruise \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --pipeline --threads 2 --out-dir build/trim-example
```

Check each entry in `scores.tsv`, open the ranked SDF files under `poses/` and keep `run.json` with your results. It records the profile, budget, software versions and model hashes.

Here are three ways to specify the pocket for your own library. Replace the coordinates with your box or provide the bound reference ligand in the receptor frame.

```sh
# Supply the center and dimensions directly.
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --center 12.5 -4.0 8.0 --size 22 20 24 --out-dir build/box

# Use the reference ligand to define the box, then discard it.
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --site reference.sdf --box-only --out-dir build/same-box

# Use the same box and let the reference ligand guide docking.
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --site reference.sdf --out-dir build/guided
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Codex skill](.agents/skills/docking/SKILL.md) · [Claude Code skill](.claude/skills/docking/SKILL.md)

## Research guide

### Can a small scoring equation compete with a neural ranker?

Plumbline separates two problems. A physics-inspired search explores where the ligand could fit. A supervised linear model learns which contacts and conformations tend to distinguish the experimental pose from other candidates for that same molecule.

| Plumbline profile | Pose coefficients | Motion coefficients | Settings | Total | Valid first poses |
|---|---:|---:|---:|---:|---:|
| Lanyard | 881 | 68 | 20 | 969 | 1,209 |
| Lugwall | 410 | 68 | 20 | 498 | 1,190 |
| Sprit | 94 | 0 | 6 | 100 | 971 |

**Lugwall recovered only 19 fewer poses than Lanyard.** Both use the same search, voting rule and coordinate updates. Lugwall shares weights across chemical environments. Sprit runs a single search and skips the learned coordinate updates. Its 100 parameters recovered 306 more poses than AutoDock Vina and five fewer than GNINA fast.

Lanyard runs three searches with different grid spacings and starting conditions. It scores the combined pool for protein–ligand contacts, solvent exposure, surface fit and internal strain. A ligand can make attractive contacts by twisting into a strained conformation. Sixteen torsion terms and 18 internal contact terms let the ranker account for that cost before it chooses a pose.

Up to 128 high-scoring candidates vote for a binding mode. The vote discounts near-duplicates and accounts for symmetry-equivalent atoms. A second equation makes small corrections to position, orientation and rotatable bonds. The output checks can repair severe clashes and strain. The receptor stays fixed.

The parameter counts include every fitted coefficient, even zero weights, and the listed numerical settings for voting and corrections. They exclude implementation constants in the shared search and chemical definitions. The [architecture](benchmarks/plumbline/ARCHITECTURE.md) describes the accounting and the [weights](benchmarks/plumbline/weights/) give the value of each term.

### How much comes from the physics and how much from fitting?

We took the same candidate poses for 11,965 external validation cases and changed only the rule for choosing the first pose. This comparison measures geometry within 2 Å, before voting, coordinate correction or physical checks.

| Selection rule | First poses within 2 Å | Recovery |
|---|---:|---:|
| Original search order | 1,654 | 13.8% |
| 16 physical terms, equally weighted after scaling | 1,784 | 14.9% |
| Same terms and signs, fitted weights | 2,549 | 21.3% |
| 355 fitted terms for contacts, chemistry and geometry | 3,333 | 27.9% |
| Add 12 terms for search energy, shape and box position | 3,610 | 30.2% |

Fitting the 16 weights gained 765 correct choices without moving an atom. Richer measurements helped again. Increasing the training set alone had diminishing returns for the 367-term equation. Going from 7,063 to 31,658 training examples added six hits on the same validation set. [Controlled experiments](benchmarks/plumbline/VALIDATION.md#physics-and-fitting)

### Does the search miss the right pose, or does the ranker miss it?

On a separate 1,600-case validation sample, one three-grid search with the Lanyard score generated a pose within 2 Å in 1,387 cases. In 1,279 cases one survived among the 128 voters. The winning pose met the threshold in 725. That gap motivated two experiments.

* **Compass Rose** preserves the first choice and uses the remaining eight slots to cover distinct binding modes. Top-nine recovery rose from 958 to 1,120 cases. At the tighter 1 Å cutoff it fell from 461 to 447.
* **Weir** explores alternative torsions and defers nearly identical candidates before voting. First-pose recovery rose from 725 to 755. Among 254 ligands with at least eight rotatable bonds it rose from 69 to 88.

These are [geometry experiments](benchmarks/plumbline/VALIDATION.md#choosing-distinct-alternatives). The release table uses the stricter joint criterion on the five public benchmarks. The best pose among nine is useful for inspecting alternative binding modes. Picking that pose with the benefit of the experimental answer would overstate first-pose accuracy.

### How much does a reference ligand help?

[Trim](docking/refine/README.md) can use a reference ligand’s heavy-atom coordinates and element types to generate and rank poses. We ran Trim twice on **2,229 cross-docks** where a different co-crystallized ligand defines the pocket. With identical boxes, Deep recovered **1,098 valid first poses (49.3%) with the reference ligand and 857 (38.4%) with just the box**. That is 241 additional recoveries.

The following table covers all 2,772 cases. Both columns use the box alone on the other 543 cases. The Trim measurements come from the frozen 0.17 study.

<!-- guided -->

| Trim profile | Box only | Mean s | Reference when available | Mean s |
|---|---:|---:|---:|---:|
| Trim Deep | 1,088 (39.2%) | 3.44 | 1,329 (47.9%) | 4.67 |
| Trim Cruise | 1,060 (38.2%) | 2.10 | 1,237 (44.6%) | 2.10 |
| Trim Scout | 901 (32.5%) | 1.72 | 1,105 (39.9%) | 1.80 |
| Trim Sprint | 439 (15.8%) | 1.21 | 774 (27.9%) | 1.24 |

<!-- /guided -->

[![Trim recovery with and without the reference ligand on the same cross-docks](benchmarks/trim/reference.svg)](benchmarks/trim/COMPARISON.md#effect-of-the-reference-ligand)

Deep uses the full search budget. Cruise retains the ensemble with one quarter of that budget. Scout uses a smaller ranker and one eighth of the budget. Sprint uses native ranking and one thirty-second of the budget. With a reference ligand, Deep can propose additional conformers for flexible queries. [Model details](docs/models.md) · [All Trim search budgets](benchmarks/trim/COMPARISON.md#search-budgets)

```sh
./bin/docking profiles --box-only --frontier
./bin/docking profiles --reference-guided --panel occupied
./bin/docking profiles --max-mean 3
```

These commands read Trim’s saved measurements. They need Python 3.11 or later and no chemistry dependencies.

## The five CPU benchmarks

A cross-dock predicts a ligand’s pose in a receptor structure determined without that ligand. A redock uses the receptor structure determined with the query itself. Our suite has 2,464 cross-docks and 308 redocks. The table gives valid first-pose counts. The column headings give the number of cases.

<!-- panels -->

| Box-only CPU method | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|
| Plumbline Lanyard | 396 | 478 | 89 | 34 | 212 |
| Plumbline Lugwall | 392 | 460 | 89 | 34 | 215 |
| Trim Deep | 349 | 427 | 94 | 36 | 182 |
| GNINA default | 345 | 392 | 96 | 31 | 199 |
| Trim Cruise | 346 | 402 | 89 | 30 | 193 |
| Plumbline Shoal | 329 | 367 | 83 | 31 | 166 |
| GNINA fast | 299 | 359 | 89 | 30 | 199 |
| Plumbline Sprit | 304 | 388 | 77 | 25 | 177 |
| Trim Scout | 300 | 328 | 75 | 24 | 174 |
| smina | 187 | 244 | 59 | 27 | 158 |
| AutoDock Vina | 172 | 258 | 52 | 24 | 159 |
| QuickVina 2 | 178 | 246 | 52 | 24 | 144 |
| Trim Sprint | 160 | 132 | 36 | 7 | 104 |

<!-- /panels -->

Lanyard led GNINA default on four of the five panels. The largest difference was on PoseX-CD, with 86 additional successes. GNINA led on Wierbowski by seven. Across all panels, GNINA also led 119 to 103 for ligands with at least eight rotatable bonds. [Breakdown by ligand flexibility](benchmarks/plumbline/RESULTS.md#ligand-flexibility)

### What information did the engines receive?

Every workflow starts from the same molecular inputs and pocket definition for a case. In the box-only comparison, the center and three edge lengths are the only information each engine receives about the location of the site. The reference comparison measures what Trim can gain when it can also use the bound structure of a different molecule.

| Cases | How the benchmark locates the pocket |
|---|---|
| 2,229 cross-docks with a reference ligand | Remove the reference ligand from the receptor. Use the midpoint of its heavy-atom bounds, add 4 Å on each side and enforce a minimum width of 20 Å on each axis. The query’s experimental coordinates play no role in defining the box. |
| 235 Astex apo cross-docks | Map binding-site residues identified around the experimental query onto the apo receptor. Center a 24 Å cube on those residues. |
| 308 PoseBusters v2 redocks | Center a 24 Å cube on the experimental query’s heavy-atom centroid. |

The last two groups use the query’s experimental structure to locate the site during benchmark setup. No engine receives that pose as the query conformer. On the 2,229 cases whose boxes come from another ligand, box-only Lanyard recovered 945 valid first poses and GNINA default recovered 816. [Input rules](benchmarks/trim/README.md#what-changes-between-modes) · [Receptor audit](benchmarks/plumbline/PROTOCOL.md#reference-ligands-in-the-receptor-file) · [External commands](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docking_benchmarks/cpu/launch.py)

### How much confidence should we place in the lead?

We excluded all 2,437 benchmark PDB identifiers from the external training roster and separated training from validation by protein accession. We also used the public benchmarks repeatedly to evaluate design choices. **These are development results.** A small equation makes the scoring rules easier to audit. It cannot eliminate selection bias.

Against GNINA default, Lanyard gained 440 cases and lost 294. Resampling receptor groups within each benchmark gives a 95% interval of **+1.05 to +9.53 percentage points** for the observed 5.27-point lead. A simultaneous interval covering all 41 Plumbline profiles against that control spans **−0.60 to +11.13 points**. The latter accounts for comparing those profiles. It cannot account for every design choice made along the way.

The lead persisted on the 781 cyclic cases whose ring and linker topology was absent from both training and validation. Lanyard recovered 339, GNINA 267. Related receptors can still occur across datasets. [Ligand overlap](benchmarks/plumbline/README.md#does-the-lead-depend-on-seeing-the-same-ligands-in-training) · [Uncertainty calculations](benchmarks/plumbline/stability.py)

### Expanded datasets and reproducibility

We expanded PoseX-CD, Wierbowski and Tide from 674 to 1,352 cross-docks. The independent [docking-benchmarks repository](https://github.com/slavanaprienko/docking-benchmarks) publishes the 678 additions alongside all 2,094 original cases, with preparation scripts, input rules, the evaluator and external engine results. Lanyard’s lead over GNINA default was 84 hits on the original cases and 62 on the additions.

To check the saved results and build the offline viewer from a checkout, run the following commands in the CPU environment. A separate benchmark checkout is only needed to repeat the underlying experiments.

```sh
python -m benchmarks.plumbline.report --check
python -m benchmarks.plumbline.publication --check
python -m benchmarks.plumbline.landfall build/landfall.html
```

[Full reproduction protocol](benchmarks/plumbline/PROTOCOL.md) · [Per-case evidence](benchmarks/plumbline/evidence/) · [All engine studies](benchmarks/README.md)

## Mooring on NVIDIA GPUs

[Mooring](docking/gpu/README.md) searches 1,024 placements and uses three neural networks to score candidates. Lodestar can rerank those candidates by matching chemical substructures to the reference ligand. The following study used the original **PoseX-CD Human 463 — Independent Pocket** panel. A different bound ligand identified each pocket. The methods could use that ligand in different ways. This is a separate comparison from the CPU box-only table.

| Engine | Valid first poses | Within 2 Å | Failed runs | Batch s/output |
|---|---:|---:|---:|---:|
| **Mooring + Lodestar** | 209/463 (45.1%) | 215/463 | 0 | Not timed |
| **Mooring** | 202/463 (43.6%) | 209/463 | 0 | 2.81 |
| GNINA | 200/463 (43.2%) | 212/463 | 0 | 8.55 |
| Uni-Dock | 133/463 (28.7%) | 135/463 | 0 | 3.22 |
| Vina-GPU 2.1 | 127/463 (27.4%) | 131/463 | 26 | 3.99 |
| AutoDock-GPU | 124/463 (26.8%) | 124/463 | 0 | 2.65 |
| Uni-Dock 2 | 123/463 (26.6%) | 125/463 | 0 | 2.94 |
| SurfDock | 119/463 (25.7%) | 168/463 | 0 | 3.02 |

GPU batch times measure seconds between successful outputs on shared hardware with varying worker counts and search budgets. Lodestar’s two-second matching limit can affect repeatability. The nine-hit difference from GNINA has a receptor-group bootstrap 95% interval of −4.1 to +8.7 percentage points. [GPU comparison protocol](benchmarks/independent/README.md)

[Set up CUDA](docs/installation.md#set-up-cuda-for-mooring), then run the GPU example. Omit `--lodestar` to run Mooring alone.

```sh
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --lodestar --out-dir build/mooring-example
```

## Virtual screening and receptor preparation

Pose prediction asks where a compound binds. Virtual screening asks which compounds to test. A high pose score alone does not show that a compound is active or estimate its binding affinity. In an [earlier four-assay LIT-PCBA study](benchmarks/results/comparison/README.md#virtual-screening), the first screen retained just 21 of 173 actives in a 793-compound shortlist. More expensive docking of those compounds could never recover the others. The Plumbline numbers above measure pose recovery.

| Available information | Workflow and output |
|---|---|
| No known site | [Predict a pocket](docs/workflows.md#dock-without-known-ligands) and review the proposed sites before docking. |
| Several receptor conformations | [Compare receptor states](docs/workflows.md#compare-receptor-states) and inspect recurring contacts and disagreements between structures. |
| Earlier co-crystal structures | [Calibrate a pocket](docs/preparation.md#calibrate-a-pocket-for-precision-ranking) and inspect the template and redocking reports. |
| Uncertain ligand chemistry | [Compare chemical states](docs/preparation.md#try-alternative-ligand-states) and keep their identities in the output. |
| Known binders or measured assay controls | [Rank with known binders](docs/workflows.md#rank-with-known-binders) or [measure the added value of docking](docs/workflows.md#check-whether-the-native-score-adds-information) on held-out compounds. |
| A library ready for screening | [Qualify the campaign](docs/workflows.md#fit-and-qualify-a-pocket-campaign) and review hit rates and enrichment before scaling up. |

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
