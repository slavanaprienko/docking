# Docking

Docking predicts how a small molecule binds in a known protein pocket. Give it a receptor, a query ligand and a search box. If you have a co-crystal structure with a different ligand in the pocket, Trim can also use that **reference ligand** to guide the search.

## Headwaters CPU study

**[Jade](research/rapids/README.md) recovered 302 of 600 cross-docks on the held-out Headwaters test.** Each prediction took 2.10 seconds on average on one CPU thread. Jade needs only the receptor, a starting conformer and the search box. Two linear models with **679 fitted coefficients** select a binding orientation and adjust the ligand while avoiding clashes. The search and scoring run without neural networks or a reference ligand.

One protein group supplied 424 of the 600 test cases. Giving each of the 33 groups equal weight, Jade recovered **57.3%** (95% interval 44.3–69.7%). Counting each case equally gives **50.3%**. A recovery requires the first pose to pass all 20 physical checks and fall within 2 Å of the experimental pose, before any separate relaxation.

We fitted the models on [Headwaters 1.0.0](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0) and froze Jade before validation. On the **validation** set below, Jade recovered 31 more cross-docks than Canopy. The difference in protein-group averages was +6.6 percentage points (paired 95% interval +2.8 to +11.1). Only Jade ran on the test set.

| Headwaters cross-docking · 366 cases | Mean over 22 groups | Valid ≤2 Å | Valid ≤1 Å | Mean s |
|---|---:|---:|---:|---:|
| Jade | 62.3% | 221 (60.4%) | 94 | 1.24 |
| Canopy | 55.8% | 190 (51.9%) | 77 | 0.66 |
| Flint | 50.8% | 201 (54.9%) | 81 | 0.64 |
| Rill | 39.3% | 167 (45.6%) | 64 | 0.61 |

Times include preparation, search, refinement and writing the pose. We ran 12 cases concurrently on AMD EPYC 9655P CPUs for validation and an EPYC 9754 for the test. The released software below used different datasets.

On [seven external CPU benchmarks](research/rapids/EXTERNAL.md), Jade recovered more first poses than Vina on six panels and QuickVina 2 on all seven. Jade led GNINA default on both redocking controls. GNINA default led on all five cross-docking panels by case count.

[Run Jade from source](research/rapids/README.md#dock-a-molecule) · [Test and validation results](research/rapids/README.md) · [Training folds and controls](research/rapids/TRAINING.md) · [Reproduce the study](research/rapids/REPRODUCE.md)

## Released software

**Docking 0.19 introduces [Leyden](benchmarks/plumbline/galvani/README.md), a box-only CPU profile for Plumbline.** Across 2,772 cases, Leyden recovered **1,247 physically valid first poses within 2 Å** of the experimental pose. GNINA default recovered 1,063. Leyden had more hits on all five benchmarks.

The biggest change was at **1 Å**. Leyden recovered **483** valid first poses at that distance, up from **371** with Lanyard, the previous best Plumbline profile. Both run on one CPU thread without neural networks.

[Download 0.19.0](https://github.com/slavanaprienko/docking/releases/tag/v0.19.0) · [Run an example](#install-and-run) · [Interactive CPU results](https://github.com/slavanaprienko/docking/releases/download/v0.19.0/docking-0.19.0-cpu.html) · [Results CSV](https://github.com/slavanaprienko/docking/releases/download/v0.19.0/docking-0.19.0-cpu.csv) · [Research guide](#research-guide)

## How well can we dock with just a box?

For each case, all engines started with the same receptor, query conformer and box. A **valid first pose** must be within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and pass all 20 PoseBusters checks. Both conditions apply to the same pose. We scored the first output before any separate relaxation and counted failures as misses.

<!-- timing -->

| Box-only CPU method | Valid ≤2 Å | Valid ≤1 Å | Mean s | Median s | AMD EPYC |
|---|---:|---:|---:|---:|---:|
| **Plumbline Leyden** | 1,247 (45.0%) | 483 (17.4%) | 8.32 | 7.98 | 7713 |
| Plumbline Lanyard | 1,209 (43.6%) | 371 (13.4%) | 7.95 | 7.58 | 7713 |
| Plumbline Lugwall | 1,190 (42.9%) | 340 (12.3%) | 7.68 | 7.35 | 7713 |
| Trim Deep | 1,088 (39.2%) | 349 (12.6%) | 3.44 | 3.38 | 9654 |
| GNINA default | 1,063 (38.3%) | 370 (13.3%) | 52.78 | 45.41 | 9575F |
| Trim Cruise | 1,060 (38.2%) | 326 (11.8%) | 2.10 | 2.02 | 9654 |
| Plumbline Shoal | 976 (35.2%) | 238 (8.6%) | 3.58 | 3.48 | 7713 |
| GNINA fast | 976 (35.2%) | 365 (13.2%) | 36.63 | 29.05 | 9575F |
| Plumbline Sprit | 971 (35.0%) | 256 (9.2%) | 4.92 | 4.51 | 7713 |
| Trim Scout | 901 (32.5%) | 241 (8.7%) | 1.72 | 1.65 | 9654 |
| smina | 675 (24.4%) | 249 (9.0%) | 43.26 | 30.58 | 9575F |
| AutoDock Vina | 665 (24.0%) | 264 (9.5%) | 53.18 | 29.40 | 9575F |
| QuickVina 2 | 644 (23.2%) | 253 (9.1%) | 22.13 | 18.91 | 9575F |
| Trim Sprint | 439 (15.8%) | 100 (3.6%) | 1.21 | 1.15 | 9654 |

<!-- /timing -->

Each command used one CPU thread. The clock includes startup, internal preparation, search, ranking and writing the poses. It excludes external input conversion and evaluation. We timed the 2,766 cases that reached the timer for every program. All 2,772 count toward accuracy. Plumbline and Trim ran 16 commands concurrently, the external engines 32. The last column identifies the processor. Hardware and load differed, so the times describe the runs we measured. [Timing protocol](benchmarks/plumbline/README.md#how-we-measured-performance)

Leyden placed 1,272 first poses within 2 Å. The physical checks rejected 25 of them. For GNINA default, the corresponding counts were 1,131 and 68. On the **2,229 cross-docks where a different ligand defined the box**, Leyden recovered 974 valid first poses and GNINA recovered 816.

The [complete Plumbline results](benchmarks/plumbline/RESULTS.md) cover 42 profiles. The [offline viewer](https://github.com/slavanaprienko/docking/releases/download/v0.19.0/docking-0.19.0-cpu.html) lets you choose a benchmark, change the RMSD threshold and see how many cases one method recovered and the other missed. [How the boxes were defined](#what-information-did-the-engines-receive) · [How to interpret these development results](#how-much-confidence-should-we-place-in-the-lead)

## Which engine should I use?

| What you have or want to learn | Where to start |
|---|---|
| One query, a box and a CPU | `./bin/docking plumbline leyden` for the highest measured box-only recovery |
| An equation small enough to inspect term by term | `./bin/docking plumbline sprit` for 100 parameters, or `lugwall` for 498. Add `--explain` to inspect a decision. |
| A ligand library and a box | `./bin/docking cpu --profile cruise` for Trim’s library workflow |
| A reference ligand in the receptor’s coordinate frame | `./bin/docking cpu --profile deep --site reference.sdf` for reference-guided Trim |
| A known site and an NVIDIA GPU | `./bin/docking gpu` for Mooring, optionally with `--lodestar` |
| Several receptor structures, measured binders or assay controls | [Compare receptor states](docs/preparation.md#compare-receptor-states) and [qualify a screening campaign](docs/workflows.md#fit-and-qualify-a-pocket-campaign) |

## Install and run

Download the complete package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.19.0/docking-0.19.0-Linux-x86_64.tar.gz) or [macOS on Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.19.0/docking-0.19.0-Darwin-arm64.tar.gz). [Verify and unpack the archive or build from source](docs/installation.md). Then run these commands in the package directory. Both CPU engines use the same Python environment.

```sh
python3.12 -m venv build/.venv
. build/.venv/bin/activate
python -m pip install -r benchmarks/requirements-cpu.txt
./bin/docking --version
```

### Dock one ligand and inspect the decision

The example places benzamidine in a 20 Å box in trypsin. The receptor and a separate ligand definition are included. This is an installation check.

```sh
./bin/docking plumbline leyden \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/leyden.sdf --explain > build/decision.json
```

Open `build/leyden.sdf` in a molecular viewer alongside `benchmarks/structures/3PTB.cif`. The SDF contains up to nine poses in rank order. To write just the winner, use `--modes 1` and a fresh output path.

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

### Reuse a receptor with Leyden

Leyden assigns fixed charges and orients polar hydrogens before it reads the query. You can save that calculation when several ligands share a receptor. The cache also stores the chain selection. Supply the box with each query.

```sh
./bin/docking plumbline prepare --receptor benchmarks/structures/3PTB.cif \
  --chain A --out build/trypsin
./bin/docking plumbline leyden --receptor build/trypsin \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/cached.sdf
```

The two commands above should give the same poses as the direct example. The benchmark times include fresh preparation for every query. [Cache contents and scoring details](benchmarks/plumbline/galvani/README.md) · [Third-party software and charge data](third_party/README.md)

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

Plumbline searches for plausible poses using a physics-inspired energy function. We fitted linear equations to distinguish poses that match the experimental structure from other poses of the same molecule. You can inspect each term with `--explain`.

| Plumbline profile | Pose coefficients | Motion coefficients | Settings | Total | Valid first poses ≤2 Å |
|---|---:|---:|---:|---:|---:|
| Leyden | 410 + 433 | 68 | 20 | 931 | 1,247 |
| Lanyard | 881 | 68 | 20 | 969 | 1,209 |
| Lugwall | 410 | 68 | 20 | 498 | 1,190 |
| Sprit | 94 | 0 | 6 | 100 | 971 |

**What changed in Leyden?** A hydrogen bond depends on the direction of the hydrogen as well as the distance between heavy atoms. Leyden places polar hydrogens on the receptor with [Reduce](third_party/README.md) and assigns fixed AMBER charges. These calculations use the protein alone. The receptor’s heavy atoms stay fixed.

Three searches produce a shared pool of poses. A 410-coefficient contact score selects up to 128 candidates. On this shortlist, Leyden adjusts the 410 contact weights and adds 10 electrostatic terms and 13 terms for polar contacts. Poses vote for a binding mode, with less weight given to near-duplicates. A separate equation adjusts position, orientation and rotatable bonds. The final checks can repair severe clashes and internal strain.

The **521** count for the final model includes 433 scoring terms, 68 motion coefficients and 20 settings. We also count the 410 fitted weights used to select the shortlist, for **931** in the full pipeline. Counts exclude fixed chemical tables and constants in the shared search. [Scoring equations](benchmarks/plumbline/galvani/README.md) · [Architecture](benchmarks/plumbline/ARCHITECTURE.md) · [Weights](benchmarks/plumbline/weights/)

**How much did the polar terms help?** On the [same 128 candidates per case](benchmarks/plumbline/galvani/README.md#what-the-polar-terms-contributed), adding charges and hydrogen geometry to a refitted contact score raised valid recovery from 1,208 to 1,247. On 11,965 separate validation pairs, the same change raised geometric recovery from 5,280 to 5,364. Estimating pKa and allowing side-chain flips gave 5,363. The validation comparison measured geometry alone at 2 Å.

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
| **Plumbline Leyden** | 409 | 484 | 99 | 34 | 221 |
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

Leyden’s largest gain over GNINA default was on PoseX-CD, with **92 additional successes**. Its leads on Wierbowski and Tide were three cases each. Flexible ligands remain difficult. For queries with at least eight rotatable bonds, GNINA recovered 119 of 439 and Leyden recovered 115. [Breakdown by ligand flexibility](benchmarks/plumbline/RESULTS.md#ligand-flexibility)

### What information did the engines receive?

Every workflow starts from the same molecular inputs and pocket definition for a case. In the box-only comparison, the center and three edge lengths are the only information each engine receives about the location of the site. The reference comparison measures what Trim can gain when it can also use the bound structure of a different molecule.

| Cases | How the benchmark locates the pocket |
|---|---|
| 2,229 cross-docks with a reference ligand | Remove the reference ligand from the receptor. Use the midpoint of its heavy-atom bounds, add 4 Å on each side and enforce a minimum width of 20 Å on each axis. The query’s experimental coordinates play no role in defining the box. |
| 235 Astex apo cross-docks | Map binding-site residues identified around the experimental query onto the apo receptor. Center a 24 Å cube on those residues. |
| 308 PoseBusters v2 redocks | Center a 24 Å cube on the experimental query’s heavy-atom centroid. |

The last two groups use the query’s experimental structure to locate the site during benchmark setup. No engine receives that pose as the query conformer. In the 2,229 independent pockets, the query’s experimental pose played no role in defining the box. At 1 Å with all 20 checks, Leyden recovered 351 poses, Lanyard 247 and GNINA default 255. [Input rules](benchmarks/trim/README.md#what-changes-between-modes) · [Receptor audit](benchmarks/plumbline/PROTOCOL.md#reference-ligands-in-the-receptor-file) · [External commands](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docking_benchmarks/cpu/launch.py)

### How much confidence should we place in the lead?

We excluded all 2,437 benchmark PDB identifiers from the external training roster and separated training from validation by protein accession. We also used the public benchmarks repeatedly to evaluate design choices. **These are development results.** A small equation makes the scoring rules easier to audit. It cannot eliminate selection bias.

Against GNINA default, Leyden gained 443 cases and lost 259. Resampling receptor groups within each benchmark gives a 95% interval of **+2.49 to +10.89 percentage points** for the observed 6.64-point lead. A simultaneous 95% interval covering all 42 Plumbline comparisons with GNINA default spans +0.76 to +12.51 points for Leyden. It accounts for those comparisons. Other design choices made during development can still affect the result.

Against Lanyard, the difference at **2 Å** was +1.37 points (95% interval −0.01 to +2.76). At **1 Å** it was +4.04 points (+2.60 to +5.71). These two intervals describe individual comparisons. [Paired results](benchmarks/plumbline/galvani/evidence/paired.csv) · [Ligand overlap](benchmarks/plumbline/README.md#does-the-lead-depend-on-seeing-the-same-ligands-in-training) · [Uncertainty across profiles](benchmarks/plumbline/stability.py)

### Expanded datasets and reproducibility

We expanded PoseX-CD, Wierbowski and Tide from 674 to 1,352 cross-docks. The independent [docking-benchmarks repository](https://github.com/slavanaprienko/docking-benchmarks) publishes the 678 additions alongside all 2,094 original cases, with preparation scripts, input rules, the evaluator and external engine results. Leyden’s lead over GNINA default was 125 hits on the original cases and 59 on the additions.

To check the saved results and build the offline viewer from a checkout, run the following commands in the CPU environment. A separate benchmark checkout is only needed to repeat the underlying experiments.

```sh
python -m benchmarks.plumbline.report --check
python -m benchmarks.plumbline.publication --check
python -m benchmarks.plumbline.galvani.comparison --check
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
