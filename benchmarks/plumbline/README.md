# Plumbline

Plumbline docks a small molecule into a known protein pocket on one CPU thread. It needs the receptor, a starting conformer of the query and the center and dimensions of a search box. A physics-based search proposes poses. A fitted equation scores their contacts with the protein and the strain within the ligand. No neural networks, decision trees or reference ligands are required.

**With 969 parameters, Lanyard recovered 1,209 valid first poses on 2,772 cases (43.6%). GNINA default recovered 1,063 (38.3%).** Lugwall came within 19 hits of Lanyard with 498 parameters. Sprit used just 100 parameters and finished five hits behind GNINA fast.

## Box-only results

A hit requires the first pose to be within 2 Å of the experimental pose and pass all 20 PoseBusters checks. Every failure counts as a miss. These selected rows show the range of speeds and model sizes. The [full tables](RESULTS.md) include every timed configuration, paired comparisons, and separate results for the original and added cases.

| CPU method | Parameters¹ | All 2,772 | Seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lanyard** | 969 | 1,209 (43.6%) | 7.95 | 396 | 478 | 89 | 34 | 212 |
| **Lugwall** | 498 | 1,190 (42.9%) | 7.68 | 392 | 460 | 89 | 34 | 215 |
| Sound | 981 | 1,187 (42.8%) | 7.72 | 384 | 473 | 86 | 34 | 210 |
| Jibwall | 991 | 1,183 (42.7%) | 7.18 | 385 | 471 | 95 | 29 | 203 |
| Safeguard | 997 | 1,102 (39.8%) | 5.49 | 346 | 450 | 90 | 32 | 184 |
| GNINA default | Control | 1,063 (38.3%) | 52.78 | 345 | 392 | 96 | 31 | 199 |
| Shoal | 997 | 976 (35.2%) | 3.58 | 329 | 367 | 83 | 31 | 166 |
| GNINA fast | Control | 976 (35.2%) | 36.63 | 299 | 359 | 89 | 30 | 199 |
| **Sprit** | 100 | 971 (35.0%) | 4.92 | 304 | 388 | 77 | 25 | 177 |
| Skiff | 100 | 832 (30.0%) | 2.93 | 258 | 319 | 66 | 27 | 162 |
| smina | Control | 675 (24.4%) | 43.26 | 187 | 244 | 59 | 27 | 158 |
| AutoDock Vina | Control | 665 (24.0%) | 53.18 | 172 | 258 | 52 | 24 | 159 |
| QuickVina 2 | Control | 644 (23.2%) | 22.13 | 178 | 246 | 52 | 24 | 144 |
| Dory | 16 | 608 (21.9%) | 2.95 | 230 | 197 | 47 | 18 | 116 |

¹ We count our fitted coefficients, including zeros, and numerical settings for voting and optional pose corrections. [Architecture and accounting](ARCHITECTURE.md) explains the scope. The four external engines use their own parameter conventions. We tested GNINA in two configurations.

### Where did the extra 146 hits come from?

**Pose accuracy accounted for most of the difference.** Lanyard placed 1,239 first poses within 2 Å, compared with GNINA’s 1,131. The physical checks rejected 30 of Lanyard’s near-native poses and 68 of GNINA’s. That gives a net advantage of 108 from geometry and another 38 from fewer rejections. At a tighter 1 Å cutoff with the same checks, the methods were almost even at 371 and 370.

Lanyard led on four of the five benchmarks. It recovered 997 of 2,464 cross-docks against GNINA’s 864, and 212 of 308 redocks against 199. Its largest gain was on PoseX-CD, with 86 more successes. GNINA led on Wierbowski by seven. Lanyard gained 84 hits on the original 2,094 cases and 62 on the 678 additions.

Ligand flexibility made a difference. With four to seven rotatable bonds, Lanyard recovered 710 of 1,392 cases and GNINA recovered 573. With eight or more, GNINA led 119 to 103. The [flexibility groups](RESULTS.md#ligand-flexibility) also differ in ligand size and receptor composition.

Lanyard gained 440 cases and lost 294 relative to GNINA. The difference was 5.27 percentage points, with a 95% interval of +1.05 to +9.53 when resampling receptor groups within each benchmark. Giving every group equal weight gave +4.21 points. These panels informed development. A [simultaneous interval](stability.py) covering all 41 comparisons against GNINA default ranged from −0.60 to +11.13 points for Lanyard. The observed lead may change on new targets.

### How many coefficients does it take?

The site, search and voting rules are identical for the following three runs. They differ in the equation used to select a pose. Each uses the same additional 68 coefficients for movement and 20 settings.

| Profile | Score weights | Main features | Valid first poses |
|---|---:|---|---:|
| Lanyard | 881 | Surface contacts, solvent exposure, internal contacts and torsion angles | 1,209 |
| Lugwall | 410 | Both surfaces, with shared weights for many chemical groups | 1,190 |
| Sound | 893 | Both surfaces and agreement with other low-energy candidates | 1,187 |

The extra 19 hits for Lanyard over Lugwall came from 120 gains and 101 losses. The difference of 0.69 points has a 95% interval of −0.58 to +2.11. The evidence for a real benefit from the larger equation is limited.

Sprit uses 94 fitted terms and six voting settings. It recovered 971 first poses versus 665 for AutoDock Vina, a gain of 11.04 points (+7.24 to +15.22). It led Vina on four benchmarks and trailed on Tide, 25 to 27. Against GNINA fast the difference was −0.18 points (−3.78 to +3.32).

### How we measured performance

Each program requested up to nine poses. We scored rank one with [symmetry-aware heavy-atom RMSD and PoseBusters 0.4.4](../box/judge.py) before any separate relaxation. The [timers](timing.py) cover 2,766 shared cases including timeouts. Six inputs failed preparation for at least one control before timing began. The accuracy denominator includes all 2,772. Each command includes startup, internal preparation, search, ranking and output. External conversions and evaluation are outside the timer.

The [Lanyard and Sprit runs](evidence/breakwater.json) and [Lugwall run](evidence/estuary.json) used an AMD EPYC 7713 with 16 concurrent single-threaded jobs. The [external controls](../trim/COMPARISON.md) used an EPYC 9575F with 32 jobs. The [full table](RESULTS.md) identifies the processor for every method. Timings from this table alone cannot establish a speed ratio at matched hardware and load.

## Run one example

Use a [source build](../../docs/installation.md) with `DOCKING_BUILD_POSE_REFINER=ON` and the [CPU dependencies](../requirements-cpu.txt). From the repository root, choose a fresh output path for each command.

```bash
query=(--receptor benchmarks/structures/3PTB.cif --chain A
       --ligand benchmarks/components/BEN.cif
       --center -1.759 14.461 16.916 --size 20 20 20)

python -m benchmarks.plumbline sprit "${query[@]}" --out build/sprit.sdf
python -m benchmarks.plumbline lugwall "${query[@]}" --out build/lugwall.sdf
python -m benchmarks.plumbline lanyard "${query[@]}" --out build/lanyard.sdf
```

The SDF contains up to nine ranked poses. The command reports the candidate count, selected indices and parameter count. Sprit runs a single search. Lugwall and Lanyard pool three searches before ranking. Run `python -m benchmarks.plumbline --help` to list all the [measured configurations](__main__.py). The [protocol](PROTOCOL.md) gives the underlying commands.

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

For the 2,229 sites defined by a different ligand, Lanyard recovered 945 valid first poses and GNINA default recovered 816. This difference is 5.79 percentage points per case and 4.16 points with equal weight for each of the 276 receptor groups. See the [breakdown by receptor group](RESULTS.md#how-much-does-the-size-of-each-receptor-group-matter) and [input protocol](../trim/README.md). PoseX-CD, Wierbowski and Tide include the benchmark extensions.

A [receptor audit](evidence/site-overlap.json) flagged 12 cases with an atom within 0.4 Å of a reference-ligand atom. Six overlaps involved protein residues. Two receptors retained FAD as a cofactor at the box center. It contributed to the original steric penalty. [Repeating those predictions](evidence/clearance/report.json) with FAD excluded changed no hits in any of the 13 affected profiles. Omitting all 12 cases leaves Lanyard ahead 1,208 to 1,062. The main results keep them all. [Audit procedure](PROTOCOL.md#reference-ligands-in-the-receptor-file)

## What drives recovery?

On the same search candidates, with all coordinates fixed, fitting just 16 weights increased geometric recovery from 1,784 to 2,549 on 11,965 external validation cases. The 367-term equation reached 3,610. [The controlled comparisons](VALIDATION.md) separate the effects of chemistry, data volume, search and pose selection. Validation measures geometry alone.

The [pilot](evidence/pilot.csv.gz) compared scores on a shared search. Unmodified search order recovered 434 valid first poses, the 45-coefficient equation 693, the 89-coefficient equation 794 and the 367-coefficient equation 893. The fitted commands also protect against severe clashes. The timed reruns of the latter two equations reproduced all 5,544 first-pose digests and decisions.

## Does the lead depend on seeing the same ligands in training?

The [training roster](../box/training/roster.jsonl.gz) excludes all 2,437 benchmark PDB identifiers. The same ligand can still appear in another structure. On the 225 cases with a matching heavy-atom graph in training, Lanyard recovered 131 poses and GNINA default recovered 128. On the remaining 2,547, the counts were 1,078 and 935.

We also removed cases where the rings and their connecting chains shared the topology of any ligand in **either training or validation**, even with different elements or bond orders. Of the 781 cyclic cases left, Lanyard recovered 339 and GNINA recovered 267. Weighting the 249 query graphs equally gave 47.1% and 39.5%. The pooled lead of 9.22 points had a wide 95% interval when we resampled receptor groups (−0.70 to +18.07). These [subsets](PROTOCOL.md#ligand-overlap) measure overlap with our own data. Related proteins and similar compounds can remain, and GNINA has its own training history.

## Check the results

To explore the results offline, run `python -m benchmarks.plumbline.landfall build/landfall.html` and open the file in a browser. [Landfall](landfall.py) checks the timing and accuracy records before it builds the chart. Choose a benchmark, a parameter limit and a recovery measure. Select any two methods to see how many cases each recovered that the other missed. The chart includes [Trim 0.17](PROTOCOL.md#verify-the-trim-baseline) with the same box-only inputs. It stores only aggregate results.

[Reproduction commands](PROTOCOL.md) · [Search and scoring settings](evidence/clock.json) · [Conformer runs](evidence/compass.json) · [Independent controls](https://github.com/slavanaprienko/docking-benchmarks/tree/22d906913bda78f3acb4683bff71ac641838d981)

```bash
python -m benchmarks.plumbline.report --check
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.standings "$E"/{clock,compass,fairway,guard,headland,wherry,estuary,breakwater}
python -m benchmarks.plumbline.compare "$E"/{clock,compass,fairway,guard,headland,wherry,estuary,breakwater}.csv.gz --against 'GNINA default'
python -m benchmarks.plumbline.changes 'GNINA default' lanyard/first "$E/breakwater.csv.gz" --family PoseBusters
python -m benchmarks.plumbline.stability
python -m benchmarks.plumbline.validation calibration
python -m benchmarks.box.audit
python -m unittest docking.plumbline.test_plumbline benchmarks.plumbline.test_fit
```

The scripts check the roster, the first-pose criterion and the link between each timed command and the pose it produced. The score files contain the RMSD, all 20 checks and the digest of the pose. The comparison reports paired differences over 10,000 bootstrap samples of receptor groups within each benchmark.
