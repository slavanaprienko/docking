# Plumbline

Plumbline docks a small molecule in a known protein pocket on one CPU thread. Give it a protein, a starting conformer of the query and the center and dimensions of a search box. Its scoring functions use fitted equations with named physical and geometric terms. No neural networks, decision trees or reference ligands are needed.

With **94 fitted coefficients and six voting settings**, Skiff recovered **832 valid first poses in 2,772 cases**. The same five benchmarks gave 675 for smina, 665 for Vina and 644 for QuickVina 2. The most accurate setting, Reach, recovered **1,056**, seven fewer than GNINA default. Shoal matched GNINA fast at 976 and averaged 3.58 seconds per ligand.

## Box-only results

A hit requires the first pose to be within 2 Å of the experimental pose and pass all 20 PoseBusters checks. The columns give hit counts. Every failure counts as a miss. Time is the mean duration of a complete invocation on one CPU thread.

| CPU method | Parameters¹ | All 2,772 | Seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GNINA default | | 1,063 (38.3%) | 52.78 | 345 | 392 | 96 | 31 | 199 |
| **Reach** | 996 | **1,056 (38.1%)** | 7.47 | 358 | 414 | 82 | 30 | 172 |
| Caravel, mixed grids | 996 | 1,053 (38.0%) | 5.74 | 347 | 416 | 86 | 28 | 176 |
| Caravel | 991 | 1,040 (37.5%) | 6.89 | 357 | 407 | 76 | 30 | 170 |
| Wake, extra conformers | 487 | 1,020 (36.8%) | 5.23 | 353 | 389 | 76 | 30 | 172 |
| Wake, both searches | 487 | 1,014 (36.6%) | 6.82 | 345 | 394 | 72 | 28 | 175 |
| Twin | 997 | 1,010 (36.4%) | 5.64 | 317 | 412 | 74 | 28 | 179 |
| **Shoal** | 997 | **976 (35.2%)** | **3.58** | 329 | 367 | 83 | 31 | 166 |
| GNINA fast | | 976 (35.2%) | 36.63 | 299 | 359 | 89 | 30 | 199 |
| Wake, flexible correction | 487 | 939 (33.9%) | 3.39 | 322 | 359 | 63 | 30 | 165 |
| Wake, rigid correction | 487 | 939 (33.9%) | 3.82 | 319 | 352 | 67 | 29 | 172 |
| Plumbline 367 | 367 | 893 (32.2%) | 3.23 | 314 | 320 | 62 | 25 | 172 |
| **Skiff** | 100 | **832 (30.0%)** | 2.93 | 258 | 319 | 66 | 27 | 162 |
| Plumbline 89 | 89 | 794 (28.6%) | 2.94 | 272 | 268 | 66 | 22 | 166 |
| smina | | 675 (24.4%) | 43.26 | 187 | 244 | 59 | 27 | 158 |
| AutoDock Vina | | 665 (24.0%) | 53.18 | 172 | 258 | 52 | 24 | 159 |
| QuickVina 2 | | 644 (23.2%) | 22.13 | 178 | 246 | 52 | 24 | 144 |

¹ We count our fitted coefficients, including zeros, and numerical settings for voting and optional pose corrections. [Architecture and accounting](ARCHITECTURE.md) explains the scope. The five external engines have their own parameter conventions.

**How close is the comparison?** Skiff recovered 394 cases that Vina missed and missed 227 that Vina recovered. The net gain was 6.02 percentage points. Resampling receptor groups within benchmarks gave a 95% interval of +2.67 to +9.97 points. Reach gained 2.89 points over GNINA fast (−0.62 to +6.47) and trailed GNINA default by 0.25 points (−3.80 to +3.04). Both GNINA comparisons remain uncertain.

On the 2,464 cross-docks, Reach recovered 884 and GNINA default 864. Giving every receptor group equal weight put Reach 0.88 points behind. On the 308 redocks, Reach placed the ligand within 2 Å in 212 cases, but 40 of those poses failed at least one physical check. Thirty involved cofactor contacts. That left 172 valid first poses, compared with 199 for GNINA default. These panels have informed development, so the results describe performance on these cases.

Each program requested up to nine poses. We scored rank one with [symmetry-aware heavy-atom RMSD and PoseBusters 0.4.4](../box/judge.py) before any separate relaxation. The [timers](timing.py) cover 2,766 shared cases, including timeouts. Six inputs failed preparation for at least one control before timing began. Each command includes startup, internal preparation, search, ranking and output. External conversions and benchmark evaluation are outside the timer.

The first [single-search comparison](evidence/clock.json) ran on an AMD EPYC 7702P. The [conformer](evidence/compass.json) and [grid comparisons](evidence/fairway.json) ran on an EPYC 7713. Both hosts used 16 simultaneous single-threaded jobs. The [external controls](../trim/COMPARISON.md) ran on an EPYC 9575F with 32 jobs. These times describe the tested machines. They cannot establish a speed ratio at matched hardware and load.

## Run one example

Use a [source build](../../docs/installation.md) with `DOCKING_BUILD_POSE_REFINER=ON` and the [CPU dependencies](../requirements-cpu.txt). From the repository root, choose a fresh output path for each command.

```bash
W=benchmarks/plumbline/weights
query=(--receptor benchmarks/structures/3PTB.cif --chain A
       --ligand benchmarks/components/BEN.cif
       --center -1.759 14.461 16.916 --size 20 20 20)

python -m docking.plumbline "${query[@]}" \
  --weights "$W/skiff.json" --basin equal --out build/skiff.sdf

python -m docking.plumbline "${query[@]}" \
  --weights "$W/caravel.json" --sampling mixed --basin medoid \
  --force "$W/force.json" --steps 2 --flexible --drift --out build/reach.sdf

python -m docking.plumbline "${query[@]}" \
  --weights "$W/caravel.json" --spacing 0.60 --shortlist 384 --basin mode \
  --force "$W/force.json" --steps 2 --flexible --drift --out build/shoal.sdf
```

The SDF contains up to nine ranked poses. The command reports the candidate count, selected indices and parameter count. Reach and Shoal use the same coefficients. Reach runs two searches and scores every candidate in detail. Shoal runs one search and reserves the detailed calculation for 384 promising candidates. The [protocol](PROTOCOL.md) lists the other configurations.

To see [why a pose won](ARCHITECTURE.md#inspect-one-decision), add `--explain`. The smallest equation, Dory, has just 16 terms. The following example prints the contributions with the largest differences between the first pose and its closest scoring competitor.

```bash
python -m docking.plumbline "${query[@]}" --weights "$W/dory.json" \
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

On the 2,229 independently located pockets, Reach recovered 842 valid first poses, GNINA default 816, GNINA fast 741 and Skiff 644. PoseX-CD, Wierbowski and Tide include the benchmark extensions. The [input protocol](../trim/README.md) fixes the starting geometry, alignment and case list.

## What drives recovery?

On the same search candidates, with all coordinates fixed, fitting just 16 weights increased geometric recovery from 1,784 to 2,549 on 11,965 external validation cases. The 367-term equation reached 3,610. [The controlled comparisons](VALIDATION.md) separate the effects of chemistry, data volume, search and pose selection. Validation measures geometry alone.

The [training roster](../box/training/roster.jsonl.gz) excludes all 2,437 distinct PDB identifiers in the public benchmarks. Related proteins and ligands can occur in other structures. The [pilot](evidence/pilot.csv.gz) compared scores on a shared search. Unmodified search order recovered 434 valid first poses, the 45-coefficient equation 693, the 89-coefficient equation 794 and the 367-coefficient equation 893. The fitted commands also protect against severe clashes. The timed reruns of the latter two equations reproduced all 5,544 first-pose digests and decisions.

## Check the results

[Reproduction commands](PROTOCOL.md) · [Search and scoring settings](evidence/clock.json) · [Conformer runs](evidence/compass.json) · [Independent controls](https://github.com/slavanaprienko/docking-benchmarks/tree/22d906913bda78f3acb4683bff71ac641838d981)

```bash
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.standings "$E/clock" "$E/compass" "$E/fairway"
python -m benchmarks.plumbline.compare "$E/clock.csv.gz" "$E/compass.csv.gz" "$E/fairway.csv.gz" --against 'GNINA default'
python -m benchmarks.plumbline.changes 'GNINA default' reach/first "$E/fairway.csv.gz" --family PoseBusters
python -m benchmarks.plumbline.validation calibration
python -m benchmarks.box.audit
python -m unittest docking.plumbline.test_plumbline benchmarks.plumbline.test_fit
```

The scripts check the roster, the first-pose criterion and the link between each timed command and the pose it produced. The score files contain the RMSD, all 20 checks and the digest of the pose. The comparison reports paired differences over 10,000 bootstrap samples of receptor groups within each benchmark.
