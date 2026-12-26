# Plumbline

Plumbline docks a small molecule in a known protein pocket on one CPU thread. Give it a protein, a starting conformer of the query and the center and dimensions of a search box. Its scoring functions use fitted equations with named physical and geometric terms. No neural networks, decision trees or reference ligands are needed.

**Lagoon recovered 1,161 valid first poses in 2,772 cases (41.9%), compared with 1,063 for GNINA default (38.3%).** Lagoon uses 973 fitted coefficients and 19 settings. Schooner recovered 1,086 poses with about half that many parameters. Launch beat Vina on each of the five benchmarks with just 94 coefficients and six voting settings.

## Box-only results

A hit requires the first pose to be within 2 Å of the experimental pose and pass all 20 PoseBusters checks. Every failure counts as a miss. These selected rows show the range of speeds and model sizes. The [full tables](RESULTS.md) include every timed configuration, paired comparisons, and separate results for the original and added cases.

| CPU method | Parameters¹ | All 2,772 | Seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lagoon** | 992 | 1,161 (41.9%) | 7.93 | 374 | 464 | 85 | 30 | 208 |
| Nacre | 989 | 1,135 (40.9%) | 7.32 | 375 | 462 | 82 | 29 | 187 |
| Safeguard | 997 | 1,102 (39.8%) | 5.49 | 346 | 450 | 90 | 32 | 184 |
| **Schooner** | 495 | 1,086 (39.2%) | 5.62 | 367 | 401 | 85 | 30 | 203 |
| GNINA default | Control | 1,063 (38.3%) | 52.78 | 345 | 392 | 96 | 31 | 199 |
| Shoal | 997 | 976 (35.2%) | 3.58 | 329 | 367 | 83 | 31 | 166 |
| GNINA fast | Control | 976 (35.2%) | 36.63 | 299 | 359 | 89 | 30 | 199 |
| **Launch** | 100 | 945 (34.1%) | 4.66 | 296 | 378 | 70 | 26 | 175 |
| Sail | 98 | 882 (31.8%) | 5.58 | 307 | 308 | 63 | 27 | 177 |
| **Skiff** | 100 | 832 (30.0%) | 2.93 | 258 | 319 | 66 | 27 | 162 |
| smina | Control | 675 (24.4%) | 43.26 | 187 | 244 | 59 | 27 | 158 |
| AutoDock Vina | Control | 665 (24.0%) | 53.18 | 172 | 258 | 52 | 24 | 159 |
| QuickVina 2 | Control | 644 (23.2%) | 22.13 | 178 | 246 | 52 | 24 | 144 |
| Dory | 16 | 608 (21.9%) | 2.95 | 230 | 197 | 47 | 18 | 116 |

¹ We count our fitted coefficients, including zeros, and numerical settings for voting and optional pose corrections. [Architecture and accounting](ARCHITECTURE.md) explains the scope. The four external engines use their own parameter conventions. We tested GNINA in two configurations.

**Where is the difference?** Lagoon recovered 953 of 2,464 cross-docks against GNINA default’s 864. On the 308 redocks the counts were 208 and 199. Lagoon led by 54 on the original 2,094 cases and by 44 on the 678 additions. PoseX-CD accounted for 72 of the 98 extra hits. GNINA led on Wierbowski and Tide. It also recovered more first poses at a tighter 1 Å cutoff, 370 to 350.

Lagoon’s lead was 3.54 percentage points. Resampling receptor groups within each benchmark gave a 95% interval of +0.05 to +7.04 points. Giving every group equal weight reduced the lead to 1.75 points. We have tried many variants on these panels. A [simultaneous interval](stability.py) across the first 26 timed profiles widened the range to −1.19 to +8.26 points. The observed lead may not carry over to other targets.

**What changed?** All four runs below used the same 905 coefficients for contacts and solvent exposure and the same 68 for ligand movement. Each row adds one step. The last two columns count changes from the preceding row.

| Profile | Procedure | Valid first poses | Gained | Lost |
|---|---|---:|---:|---:|
| Mantle | Two searches, with different grids and conformers | 1,106 | Baseline | Baseline |
| Nacre | Add a third search on a 0.45 Å grid | 1,135 | 96 | 67 |
| Reef | Penalize clashes with structural cofactors and metals in the receptor | 1,156 | 22 | 1 |
| Lagoon | Correct severe internal strain in the ligand | 1,161 | 7 | 2 |

The [cofactor step](evidence/nacre-reef.json) could affect 353 cases. It changed the first candidate in 32 cases. The [strain correction](evidence/reef-lagoon.json) moved 282 first poses and left the candidate order unchanged. Its runtime is included.

**How much does the search matter?** Skiff and Launch use the same 94 fitted coefficients and six voting settings. Launch adds ring conformers, pocket contact starts and fragment placement, and uses a different seed. It gained 255 hits and lost 142. That is a net gain of 4.08 points (95% interval +2.37 to +5.89). Launch beat Vina by 10.10 points (+6.36 to +14.26).

**How much does the equation matter?** Sail and Schooner run the same search, force updates and protections against clashes and strain. Replacing Sail’s 16-term ranking equation with Schooner’s 413 terms gained 340 hits and lost 136. The gain was 7.36 points (+4.63 to +10.09). Against GNINA default, Schooner gained 0.83 points (−2.92 to +4.37). These intervals describe individual comparisons and do not adjust for model selection.

Each program requested up to nine poses. We scored rank one with [symmetry-aware heavy-atom RMSD and PoseBusters 0.4.4](../box/judge.py) before any separate relaxation. The [timers](timing.py) cover 2,766 shared cases, including timeouts. Six inputs failed preparation for at least one control before timing began. Each command includes startup, internal preparation, search, ranking and output. External conversions and benchmark evaluation are outside the timer.

The [single-search](evidence/clock.json) and [strain and third-grid](evidence/guard.json) comparisons ran on an AMD EPYC 7702P. The [conformer](evidence/compass.json), [grid](evidence/fairway.json), [solvent exposure](evidence/headland.json) and [compact score](evidence/wherry.json) comparisons ran on an EPYC 7713. All used 16 simultaneous single-threaded jobs. The [external controls](../trim/COMPARISON.md) ran on an EPYC 9575F with 32 jobs. These times describe the tested machines. They cannot establish a speed ratio at matched hardware and load.

The [breakdown by rotatable bonds](RESULTS.md#ligand-flexibility) shows a weakness shared by Lagoon and Schooner. With four to seven rotatable bonds, they recovered 662 and 634 of 1,392 poses, compared with 573 for GNINA default. With eight or more bonds, they recovered 100 and 95 of 439, compared with 119 for GNINA. These groups also differ in receptor composition and ligand size.

## Run one example

Use a [source build](../../docs/installation.md) with `DOCKING_BUILD_POSE_REFINER=ON` and the [CPU dependencies](../requirements-cpu.txt). From the repository root, choose a fresh output path for each command.

```bash
query=(--receptor benchmarks/structures/3PTB.cif --chain A
       --ligand benchmarks/components/BEN.cif
       --center -1.759 14.461 16.916 --size 20 20 20)

python -m benchmarks.plumbline skiff "${query[@]}" --out build/skiff.sdf
python -m benchmarks.plumbline launch "${query[@]}" --out build/launch.sdf
python -m benchmarks.plumbline schooner "${query[@]}" --out build/schooner.sdf
python -m benchmarks.plumbline lagoon "${query[@]}" --out build/lagoon.sdf
python -m benchmarks.plumbline safeguard "${query[@]}" --out build/safeguard.sdf
python -m benchmarks.plumbline shoal "${query[@]}" --out build/shoal.sdf
```

The SDF contains up to nine ranked poses. The command reports the candidate count, selected indices and parameter count. Safeguard runs two searches and scores every candidate in detail. Shoal runs one search and reserves the detailed calculation for 384 promising candidates. Run `python -m benchmarks.plumbline --help` to see all the names. Each [short command](__main__.py) uses the weights and settings from a timed run. The [protocol](PROTOCOL.md) gives the underlying commands.

To see [why a pose won](ARCHITECTURE.md#inspect-one-decision), add `--explain`. The smallest equation, Dory, has just 16 terms. The following example prints the contributions with the largest differences between the first pose and its closest scoring competitor.

```bash
python -m docking.plumbline "${query[@]}" --weights benchmarks/plumbline/weights/dory.json \
  --out build/dory.sdf --explain > build/dory.json
python - <<'PY'
import json
with open("build/dory.json") as f:
    decision = json.load(f)["explanation"]
print(decision["gap"])
for term in decision["terms"][:5]:
    print(term["name"], term["difference"])
PY
```

## Where the box comes from

Every method starts with the same receptor, query conformer and numerical box. The box alone identifies the site. For 2,229 cross-docks a different co-crystallized ligand defines the box. For 235 apo cross-docks the benchmark maps residues around the experimental query to the apo receptor. For 308 redocks it uses the experimental query centroid. Those last 543 boxes carry information about the query location.

On the 2,229 independently located pockets, Lagoon recovered 900 valid first poses against GNINA default’s 816. Larger groups account for most of the 3.77-point lead. When each of the 276 receptor groups counts equally, the difference falls to 0.14 points. On PoseX-CD alone the lead rises from 7.78 to 10.43 points under the same weighting. See the [breakdown by receptor group](RESULTS.md#how-much-does-the-size-of-each-receptor-group-matter) and [input protocol](../trim/README.md). PoseX-CD, Wierbowski and Tide include the benchmark extensions.

The [receptor audit](evidence/site-overlap.json) found 12 cases where at least one atom of the reference ligand lay within 0.4 Å of an atom in the supplied receptor. Six overlaps involved protein residues. In six others the receptor retained a separate molecule, including two copies of FAD that contributed to Lagoon’s steric penalty. Both Lagoon and GNINA missed both FAD cases. The tables keep all cases. Omitting **all 12** as a sensitivity check leaves the gap unchanged at 1,160 versus 1,062 of 2,760. [Audit procedure](PROTOCOL.md#reference-ligands-in-the-receptor-file)

## What drives recovery?

On the same search candidates, with all coordinates fixed, fitting just 16 weights increased geometric recovery from 1,784 to 2,549 on 11,965 external validation cases. The 367-term equation reached 3,610. [The controlled comparisons](VALIDATION.md) separate the effects of chemistry, data volume, search and pose selection. Validation measures geometry alone.

The [pilot](evidence/pilot.csv.gz) compared scores on a shared search. Unmodified search order recovered 434 valid first poses, the 45-coefficient equation 693, the 89-coefficient equation 794 and the 367-coefficient equation 893. The fitted commands also protect against severe clashes. The timed reruns of the latter two equations reproduced all 5,544 first-pose digests and decisions.

## Does the lead depend on seeing the same ligands in training?

The [training roster](../box/training/roster.jsonl.gz) excludes all 2,437 benchmark PDB identifiers. The same ligand can still appear in another structure. We [compared the heavy-atom connectivity](PROTOCOL.md#ligand-overlap) of each query with every ligand in the training partition. On the 225 cases with a match, Lagoon and GNINA default tied at 128 hits each. On the 2,547 remaining cases, Lagoon led 1,033 to 935.

We also removed cases where the rings and their connecting chains had the same topology as any ligand in **either training or validation**, even with different elements or bond orders. Among the 781 cyclic cases left, Lagoon led 315 to 267. Giving each of the 249 distinct query graphs equal weight gave 45.1% versus 39.5%. The pooled lead of 6.15 points had a wide 95% interval when we resampled the 169 receptor groups (−2.04 to +12.34). These [subsets](evidence/chartroom.csv.gz) measure overlap with our own data. Related proteins and similar compounds can remain, and GNINA has its own training history.

## Check the results

To explore the results offline, run `python -m benchmarks.plumbline.landfall build/landfall.html` and open the file in a browser. [Landfall](landfall.py) checks the timing and accuracy records before it builds the chart. Choose a benchmark, a parameter limit and a recovery measure. Select any two methods to see how many cases each recovered that the other missed. The chart includes [Trim 0.17](PROTOCOL.md#verify-the-trim-baseline) with the same box-only inputs. It stores only aggregate results.

[Reproduction commands](PROTOCOL.md) · [Search and scoring settings](evidence/clock.json) · [Conformer runs](evidence/compass.json) · [Independent controls](https://github.com/slavanaprienko/docking-benchmarks/tree/22d906913bda78f3acb4683bff71ac641838d981)

```bash
python -m benchmarks.plumbline.report --check
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.standings "$E"/{clock,compass,fairway,guard,headland,wherry}
python -m benchmarks.plumbline.compare "$E"/{clock,compass,fairway,guard,headland,wherry}.csv.gz --against 'GNINA default'
python -m benchmarks.plumbline.changes 'GNINA default' lagoon/first "$E/headland.csv.gz" --family PoseBusters
python -m benchmarks.plumbline.stability --studies clock compass fairway guard headland wherry
python -m benchmarks.plumbline.validation calibration
python -m benchmarks.box.audit
python -m unittest docking.plumbline.test_plumbline benchmarks.plumbline.test_fit
```

The scripts check the roster, the first-pose criterion and the link between each timed command and the pose it produced. The score files contain the RMSD, all 20 checks and the digest of the pose. The comparison reports paired differences over 10,000 bootstrap samples of receptor groups within each benchmark.
