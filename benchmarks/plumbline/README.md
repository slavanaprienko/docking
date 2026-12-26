# Plumbline

Plumbline docks a small molecule in a known protein pocket on one CPU thread. Give it a protein, a starting conformer of the query and the center and dimensions of a search box. Its scoring functions use fitted equations with named physical and geometric terms. No neural networks, decision trees or reference ligands are needed.

**Schooner recovered 1,086 valid first poses in 2,772 cases with 481 fitted coefficients and 14 settings.** GNINA default recovered 1,063. The two methods effectively tied when each receptor group counted equally. The strongest overall count was 1,102 for Safeguard and Steered.

## Box-only results

A hit requires the first pose to be within 2 Å of the experimental pose and pass all 20 PoseBusters checks. Every failure counts as a miss. These selected rows show the range of speeds and model sizes. The [full tables](RESULTS.md) include every timed configuration, paired comparisons, and separate results for the original and added cases.

| CPU method | Parameters¹ | All 2,772 | Seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Safeguard** | 997 | 1,102 (39.8%) | 5.49 | 346 | 450 | 90 | 32 | 184 |
| Steered | 999 | 1,102 (39.8%) | 7.24 | 349 | 460 | 83 | 29 | 181 |
| Harbor | 999 | 1,093 (39.4%) | 7.44 | 364 | 417 | 86 | 30 | 196 |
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

¹ We count our fitted coefficients, including zeros, and numerical settings for voting and optional pose corrections. [Architecture and accounting](ARCHITECTURE.md) explains the scope. The five external engines have their own parameter conventions.

**Where is the difference?** Safeguard recovered 918 of 2,464 cross-docks against GNINA default's 864. On the 308 redocks, GNINA led 199 to 184. The pooled gain depends on the added cases. Safeguard trailed by nine on the 2,094 original cases and led by 48 on the 678 additions. It gained 49 on the PoseX-CD extension and lost one across the other two extensions.

The paired difference was +1.41 percentage points. Resampling receptor groups within each benchmark gave a 95% interval of −2.03 to +4.74 points. Giving every group equal weight put Safeguard 1.86 points behind. The evidence is stronger against GNINA fast (+4.55 points, +0.95 to +8.40) and for Skiff against Vina (+6.02 points, +2.67 to +9.97). These panels have informed development.

**What changed?** Tack uses two searches and a fitted contact equation. Safeguard adds a restrained ligand-only correction for severe strain. It adjusted 296 first poses, gained 15 hits and lost one, with no changes in candidate order. Steered reached the same total with a third search that uses the fitted forces to guide placement. It never runs the strain correction.

**How much does the search matter?** Skiff and Launch use the same 94 fitted coefficients and six voting settings. Launch adds ring conformers, pocket contact starts and fragment placement, and uses a different seed. It gained 255 hits and lost 142. That is a net gain of 4.08 points (95% interval +2.37 to +5.89). Launch beat Vina by 10.10 points (+6.36 to +14.26).

**How much does the equation matter?** Sail and Schooner run the same search, force updates and protections against clashes and strain. Replacing Sail’s 16-term ranking equation with Schooner’s 413 terms gained 340 hits and lost 136. The gain was 7.36 points (+4.63 to +10.09). Against GNINA default, Schooner gained 0.83 points (−2.92 to +4.37). These intervals describe individual comparisons and do not adjust for model selection.

Each program requested up to nine poses. We scored rank one with [symmetry-aware heavy-atom RMSD and PoseBusters 0.4.4](../box/judge.py) before any separate relaxation. The [timers](timing.py) cover 2,766 shared cases, including timeouts. Six inputs failed preparation for at least one control before timing began. Each command includes startup, internal preparation, search, ranking and output. External conversions and benchmark evaluation are outside the timer.

The [single-search](evidence/clock.json) and [strain and third-grid](evidence/guard.json) comparisons ran on an AMD EPYC 7702P. The [conformer](evidence/compass.json), [grid](evidence/fairway.json) and [compact score](evidence/wherry.json) comparisons ran on an EPYC 7713. All used 16 simultaneous single-threaded jobs. The [external controls](../trim/COMPARISON.md) ran on an EPYC 9575F with 32 jobs. These times describe the tested machines. They cannot establish a speed ratio at matched hardware and load.

The [breakdown by rotatable bonds](RESULTS.md#ligand-flexibility) shows a weakness shared by Safeguard and Schooner. With four to seven rotatable bonds, they recovered 641 and 634 of 1,392 poses, compared with 573 for GNINA default. With eight or more bonds, they recovered 94 and 95 of 439, compared with 119 for GNINA. These groups also differ in receptor composition and ligand size.

## Run one example

Use a [source build](../../docs/installation.md) with `DOCKING_BUILD_POSE_REFINER=ON` and the [CPU dependencies](../requirements-cpu.txt). From the repository root, choose a fresh output path for each command.

```bash
query=(--receptor benchmarks/structures/3PTB.cif --chain A
       --ligand benchmarks/components/BEN.cif
       --center -1.759 14.461 16.916 --size 20 20 20)

python -m benchmarks.plumbline skiff "${query[@]}" --out build/skiff.sdf
python -m benchmarks.plumbline launch "${query[@]}" --out build/launch.sdf
python -m benchmarks.plumbline schooner "${query[@]}" --out build/schooner.sdf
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

On the 2,229 independently located pockets, Steered recovered 881 valid first poses, Safeguard 877, GNINA default 816, GNINA fast 741 and Skiff 644. PoseX-CD, Wierbowski and Tide include the benchmark extensions. The [input protocol](../trim/README.md) fixes the starting geometry, alignment and case list.

## What drives recovery?

On the same search candidates, with all coordinates fixed, fitting just 16 weights increased geometric recovery from 1,784 to 2,549 on 11,965 external validation cases. The 367-term equation reached 3,610. [The controlled comparisons](VALIDATION.md) separate the effects of chemistry, data volume, search and pose selection. Validation measures geometry alone.

The [training roster](../box/training/roster.jsonl.gz) excludes all 2,437 distinct PDB identifiers in the public benchmarks. Related proteins and ligands can occur in other structures. The [pilot](evidence/pilot.csv.gz) compared scores on a shared search. Unmodified search order recovered 434 valid first poses, the 45-coefficient equation 693, the 89-coefficient equation 794 and the 367-coefficient equation 893. The fitted commands also protect against severe clashes. The timed reruns of the latter two equations reproduced all 5,544 first-pose digests and decisions.

## Check the results

[Reproduction commands](PROTOCOL.md) · [Search and scoring settings](evidence/clock.json) · [Conformer runs](evidence/compass.json) · [Independent controls](https://github.com/slavanaprienko/docking-benchmarks/tree/22d906913bda78f3acb4683bff71ac641838d981)

```bash
python -m benchmarks.plumbline.report --check
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.standings "$E/clock" "$E/compass" "$E/fairway" "$E/guard"
python -m benchmarks.plumbline.compare "$E/clock.csv.gz" "$E/compass.csv.gz" "$E/fairway.csv.gz" "$E/guard.csv.gz" --against 'GNINA default'
python -m benchmarks.plumbline.changes 'GNINA default' safeguard/first "$E/guard.csv.gz" --family PoseBusters
python -m benchmarks.plumbline.validation calibration
python -m benchmarks.box.audit
python -m unittest docking.plumbline.test_plumbline benchmarks.plumbline.test_fit
```

The scripts check the roster, the first-pose criterion and the link between each timed command and the pose it produced. The score files contain the RMSD, all 20 checks and the digest of the pose. The comparison reports paired differences over 10,000 bootstrap samples of receptor groups within each benchmark.
