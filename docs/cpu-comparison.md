# Plumbline and Trim on the expanded CPU benchmarks

These development studies cover 2,772 cases from five benchmarks, including 678 additions. The [Truss and Jade study](../research/keystone/external/README.md) uses separate panels because 33 additions entered the Headwaters training set. Compare methods within each study.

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

Each command used one CPU thread. The clock includes startup, internal preparation, search, ranking and writing the poses. It excludes external input conversion and evaluation. We timed the 2,766 cases that reached the timer for every program. All 2,772 count toward accuracy. Plumbline and Trim ran 16 commands concurrently, the external engines 32. The last column identifies the processor. Hardware and load differed, so the times describe the runs we measured. [Timing protocol](../benchmarks/plumbline/README.md#how-we-measured-performance)

Leyden placed 1,272 first poses within 2 Å. The physical checks rejected 25 of them. For GNINA default, the corresponding counts were 1,131 and 68. On the **2,229 cross-docks where a different ligand defined the box**, Leyden recovered 974 valid first poses and GNINA recovered 816.

The [complete Plumbline results](../benchmarks/plumbline/RESULTS.md) cover 42 profiles. The [offline viewer](https://github.com/slavanaprienko/docking/releases/download/v0.19.0/docking-0.19.0-cpu.html) lets you choose a benchmark, change the RMSD threshold and see how many cases one method recovered and the other missed. [How the boxes were defined](#what-information-did-the-engines-receive) · [How to interpret these development results](#how-much-confidence-should-we-place-in-the-lead)

## Run the examples

Use [the Plumbline and Trim environment](installation.md#install-the-python-tools) and start in the project root.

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

The two commands above should give the same poses as the direct example. The benchmark times include fresh preparation for every query. [Cache contents and scoring details](../benchmarks/plumbline/galvani/README.md) · [Third-party software and charge data](../third_party/README.md)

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

[More examples](../examples/README.md) · [Command reference](command-reference.md) · [Protein and ligand preparation](preparation.md) · [Codex skill](../.agents/skills/docking/SKILL.md) · [Claude Code skill](../.claude/skills/docking/SKILL.md)

## Research guide

### Can a small scoring equation compete with a neural ranker?

Plumbline searches for plausible poses using a physics-inspired energy function. We fitted linear equations to distinguish poses that match the experimental structure from other poses of the same molecule. You can inspect each term with `--explain`.

| Plumbline profile | Pose coefficients | Motion coefficients | Settings | Total | Valid first poses ≤2 Å |
|---|---:|---:|---:|---:|---:|
| Leyden | 410 + 433 | 68 | 20 | 931 | 1,247 |
| Lanyard | 881 | 68 | 20 | 969 | 1,209 |
| Lugwall | 410 | 68 | 20 | 498 | 1,190 |
| Sprit | 94 | 0 | 6 | 100 | 971 |

**What changed in Leyden?** A hydrogen bond depends on the direction of the hydrogen as well as the distance between heavy atoms. Leyden places polar hydrogens on the receptor with [Reduce](../third_party/README.md) and assigns fixed AMBER charges. These calculations use the protein alone. The receptor’s heavy atoms stay fixed.

Three searches produce a shared pool of poses. A 410-coefficient contact score selects up to 128 candidates. On this shortlist, Leyden adjusts the 410 contact weights and adds 10 electrostatic terms and 13 terms for polar contacts. Poses vote for a binding mode, with less weight given to near-duplicates. A separate equation adjusts position, orientation and rotatable bonds. The final checks can repair severe clashes and internal strain.

The **521** count for the final model includes 433 scoring terms, 68 motion coefficients and 20 settings. We also count the 410 fitted weights used to select the shortlist, for **931** in the full pipeline. Counts exclude fixed chemical tables and constants in the shared search. [Scoring equations](../benchmarks/plumbline/galvani/README.md) · [Architecture](../benchmarks/plumbline/ARCHITECTURE.md) · [Weights](../benchmarks/plumbline/weights/)

**How much did the polar terms help?** On the [same 128 candidates per case](../benchmarks/plumbline/galvani/README.md#what-the-polar-terms-contributed), adding charges and hydrogen geometry to a refitted contact score raised valid recovery from 1,208 to 1,247. On 11,965 separate validation pairs, the same change raised geometric recovery from 5,280 to 5,364. Estimating pKa and allowing side-chain flips gave 5,363. The validation comparison measured geometry alone at 2 Å.

### How much comes from the physics and how much from fitting?

We took the same candidate poses for 11,965 external validation cases and changed only the rule for choosing the first pose. This comparison measures geometry within 2 Å, before voting, coordinate correction or physical checks.

| Selection rule | First poses within 2 Å | Recovery |
|---|---:|---:|
| Original search order | 1,654 | 13.8% |
| 16 physical terms, equally weighted after scaling | 1,784 | 14.9% |
| Same terms and signs, fitted weights | 2,549 | 21.3% |
| 355 fitted terms for contacts, chemistry and geometry | 3,333 | 27.9% |
| Add 12 terms for search energy, shape and box position | 3,610 | 30.2% |

Fitting the 16 weights gained 765 correct choices without moving an atom. Richer measurements helped again. Increasing the training set alone had diminishing returns for the 367-term equation. Going from 7,063 to 31,658 training examples added six hits on the same validation set. [Controlled experiments](../benchmarks/plumbline/VALIDATION.md#physics-and-fitting)

### Does the search miss the right pose, or does the ranker miss it?

On a separate 1,600-case validation sample, one three-grid search with the Lanyard score generated a pose within 2 Å in 1,387 cases. In 1,279 cases one survived among the 128 voters. The winning pose met the threshold in 725. That gap motivated two experiments.

* **Compass Rose** preserves the first choice and uses the remaining eight slots to cover distinct binding modes. Top-nine recovery rose from 958 to 1,120 cases. At the tighter 1 Å cutoff it fell from 461 to 447.
* **Weir** explores alternative torsions and defers nearly identical candidates before voting. First-pose recovery rose from 725 to 755. Among 254 ligands with at least eight rotatable bonds it rose from 69 to 88.

These are [geometry experiments](../benchmarks/plumbline/VALIDATION.md#choosing-distinct-alternatives). The release table uses the stricter joint criterion on the five public benchmarks. The best pose among nine is useful for inspecting alternative binding modes. Picking that pose with the benefit of the experimental answer would overstate first-pose accuracy.

### How much does a reference ligand help?

[Trim](../docking/refine/README.md) can use a reference ligand’s heavy-atom coordinates and element types to generate and rank poses. We ran Trim twice on **2,229 cross-docks** where a different co-crystallized ligand defines the pocket. With identical boxes, Deep recovered **1,098 valid first poses (49.3%) with the reference ligand and 857 (38.4%) with just the box**. That is 241 additional recoveries.

The following table covers all 2,772 cases. Both columns use the box alone on the other 543 cases. The Trim measurements come from the frozen 0.17 study.

<!-- guided -->

| Trim profile | Box only | Mean s | Reference when available | Mean s |
|---|---:|---:|---:|---:|
| Trim Deep | 1,088 (39.2%) | 3.44 | 1,329 (47.9%) | 4.67 |
| Trim Cruise | 1,060 (38.2%) | 2.10 | 1,237 (44.6%) | 2.10 |
| Trim Scout | 901 (32.5%) | 1.72 | 1,105 (39.9%) | 1.80 |
| Trim Sprint | 439 (15.8%) | 1.21 | 774 (27.9%) | 1.24 |

<!-- /guided -->

[![Trim recovery with and without the reference ligand on the same cross-docks](../benchmarks/trim/reference.svg)](../benchmarks/trim/COMPARISON.md#effect-of-the-reference-ligand)

Deep uses the full search budget. Cruise retains the ensemble with one quarter of that budget. Scout uses a smaller ranker and one eighth of the budget. Sprint uses native ranking and one thirty-second of the budget. With a reference ligand, Deep can propose additional conformers for flexible queries. [Model details](models.md) · [All Trim search budgets](../benchmarks/trim/COMPARISON.md#search-budgets)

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

Leyden’s largest gain over GNINA default was on PoseX-CD, with **92 additional successes**. Its leads on Wierbowski and Tide were three cases each. Flexible ligands remain difficult. For queries with at least eight rotatable bonds, GNINA recovered 119 of 439 and Leyden recovered 115. [Breakdown by ligand flexibility](../benchmarks/plumbline/RESULTS.md#ligand-flexibility)

### What information did the engines receive?

Every workflow starts from the same molecular inputs and pocket definition for a case. In the box-only comparison, the center and three edge lengths are the only information each engine receives about the location of the site. The reference comparison measures what Trim can gain when it can also use the bound structure of a different molecule.

| Cases | How the benchmark locates the pocket |
|---|---|
| 2,229 cross-docks with a reference ligand | Remove the reference ligand from the receptor. Use the midpoint of its heavy-atom bounds, add 4 Å on each side and enforce a minimum width of 20 Å on each axis. The query’s experimental coordinates play no role in defining the box. |
| 235 Astex apo cross-docks | Map binding-site residues identified around the experimental query onto the apo receptor. Center a 24 Å cube on those residues. |
| 308 PoseBusters v2 redocks | Center a 24 Å cube on the experimental query’s heavy-atom centroid. |

The last two groups use the query’s experimental structure to locate the site during benchmark setup. No engine receives that pose as the query conformer. In the 2,229 independent pockets, the query’s experimental pose played no role in defining the box. At 1 Å with all 20 checks, Leyden recovered 351 poses, Lanyard 247 and GNINA default 255. [Input rules](../benchmarks/trim/README.md#what-changes-between-modes) · [Receptor audit](../benchmarks/plumbline/PROTOCOL.md#reference-ligands-in-the-receptor-file) · [External commands](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docking_benchmarks/cpu/launch.py)

### How much confidence should we place in the lead?

We excluded all 2,437 benchmark PDB identifiers from the external training roster and separated training from validation by protein accession. We also used the public benchmarks repeatedly to evaluate design choices. **These are development results.** A small equation makes the scoring rules easier to audit. It cannot eliminate selection bias.

Against GNINA default, Leyden gained 443 cases and lost 259. Resampling receptor groups within each benchmark gives a 95% interval of **+2.49 to +10.89 percentage points** for the observed 6.64-point lead. A simultaneous 95% interval covering all 42 Plumbline comparisons with GNINA default spans +0.76 to +12.51 points for Leyden. It accounts for those comparisons. Other design choices made during development can still affect the result.

Against Lanyard, the difference at **2 Å** was +1.37 points (95% interval −0.01 to +2.76). At **1 Å** it was +4.04 points (+2.60 to +5.71). These two intervals describe individual comparisons. [Paired results](../benchmarks/plumbline/galvani/evidence/paired.csv) · [Ligand overlap](../benchmarks/plumbline/README.md#does-the-lead-depend-on-seeing-the-same-ligands-in-training) · [Uncertainty across profiles](../benchmarks/plumbline/stability.py)

### Expanded datasets and reproducibility

We expanded PoseX-CD, Wierbowski and Tide from 674 to 1,352 cross-docks. The independent [docking-benchmarks repository](https://github.com/slavanaprienko/docking-benchmarks) publishes the 678 additions alongside all 2,094 original cases, with preparation scripts, input rules, the evaluator and external engine results. Leyden’s lead over GNINA default was 125 hits on the original cases and 59 on the additions.

To check the saved results and build the offline viewer from a checkout, run the following commands in the CPU environment. A separate benchmark checkout is only needed to repeat the underlying experiments.

```sh
python -m benchmarks.plumbline.report --check
python -m benchmarks.plumbline.publication --check
python -m benchmarks.plumbline.galvani.comparison --check
python -m benchmarks.plumbline.landfall build/landfall.html
```

[Full reproduction protocol](../benchmarks/plumbline/PROTOCOL.md) · [Per-case evidence](../benchmarks/plumbline/evidence/) · [All engine studies](../benchmarks/README.md)
