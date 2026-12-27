# Plumbline

Plumbline docks a small molecule into a known protein pocket on one CPU thread. It needs the receptor, a starting conformer of the query and the center and dimensions of a search box. A physics-based search proposes poses. A fitted equation scores their contacts with the protein and the strain within the ligand. No neural networks, decision trees or reference ligands are required.

**[Leyden](galvani/README.md) recovered 1,247 valid first poses in 2,772 cases (45.0%).** GNINA default recovered 1,063 (38.3%). The clearest change from Lanyard is the first pose’s precision. With the cutoff tightened from 2 Å to 1 Å, Leyden recovered 483 valid poses, Lanyard 371 and GNINA default 370.

## Box-only results

A hit requires the first pose to be within 2 Å of the experimental pose and pass all 20 PoseBusters checks. Every failure counts as a miss. These selected rows show the range of speeds and model sizes. The [full tables](RESULTS.md) include every timed configuration, paired comparisons, and separate results for the original and added cases.

| CPU method | Parameters¹ | All 2,772 | Seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Leyden** | 931 | 1,247 (45.0%) | 8.32 | 409 | 484 | 99 | 34 | 221 |
| Lanyard | 969 | 1,209 (43.6%) | 7.95 | 396 | 478 | 89 | 34 | 212 |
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

### Where did the extra 184 hits come from?

Leyden placed 1,272 first poses within 2 Å, compared with 1,131 for GNINA default. Physical checks rejected 25 of Leyden’s near-native poses and 68 of GNINA’s. That accounts for the difference of 184 valid poses.

On cross-docks, Leyden recovered 1,026 of 2,464 poses and GNINA recovered 864. On redocks, the counts were 221 of 308 and 199. The largest difference came from PoseX-CD, with 92 more successes for Leyden. The smallest were three cases each on Tide and Wierbowski.

For ligands with four to seven rotatable bonds, Leyden recovered 719 of 1,392 cases and GNINA recovered 573. With eight or more, GNINA led 119 to 115. The [flexibility groups](RESULTS.md#ligand-flexibility) also differ in ligand size and receptor composition.

Leyden gained 443 cases and lost 259 relative to GNINA. The difference was 6.64 percentage points, with a 95% interval of +2.49 to +10.89 when resampling receptor groups within each benchmark. Giving each group equal weight gave +5.57 points. A simultaneous 95% interval for the 42 measured Plumbline profiles compared with GNINA default gives +0.76 to +12.51 points for Leyden. These panels informed model development. See the [paired counts](galvani/evidence/paired.csv) and [sensitivity to comparing multiple profiles](stability.py).

### How many coefficients does it take?

Leyden first uses 410 fitted weights to select up to 128 poses. It updates the 410 contact terms and adds 23 measurements of electrostatics and polar geometry. This second step uses 433 additional fitted weights. The final equation, motion and settings account for 521 parameters. Counting the shortlist as well gives **931**.

| Profile | Fitted scoring weights | Motion weights | Other settings | Total | Valid ≤2 Å | Valid ≤1 Å |
|---|---:|---:|---:|---:|---:|---:|
| Leyden | 410 + 433 | 68 | 20 | 931 | 1,247 | 483 |
| Lanyard | 881 | 68 | 20 | 969 | 1,209 | 371 |

Leyden gained 145 cases over Lanyard and lost 107. The 1.37-point difference at 2 Å has a 95% interval of −0.01 to +2.76. At 1 Å Leyden gained 183 and lost 71, a difference of 4.04 points (+2.60 to +5.71). [Which terms helped?](galvani/README.md#what-the-polar-terms-contributed)

Sprit uses 94 fitted terms and six voting settings. It recovered 971 first poses versus 665 for AutoDock Vina, a gain of 11.04 points (+7.24 to +15.22). It led Vina on four benchmarks and trailed on Tide, 25 to 27. Against GNINA fast the difference was −0.18 points (−3.78 to +3.32).

### How we measured performance

Each program requested up to nine poses. We scored rank one with [symmetry-aware heavy-atom RMSD and PoseBusters 0.4.4](../box/judge.py) before any separate relaxation. The [timers](timing.py) cover 2,766 shared cases including timeouts. Six inputs failed preparation for at least one control before timing began. The accuracy denominator includes all 2,772. Each command includes startup, internal preparation, search, ranking and output. External conversions and evaluation are outside the timer.

The [Leyden](evidence/leyden.json), [Lanyard and Sprit](evidence/breakwater.json) and [Lugwall](evidence/estuary.json) runs used an AMD EPYC 7713 with 16 concurrent single-threaded jobs. The [external controls](../trim/COMPARISON.md) used an EPYC 9575F with 32 jobs. The [full table](RESULTS.md) identifies the processor for every method. Timings from this table alone cannot establish a speed ratio at matched hardware and load.

## Run one example

Use a full CPU download or a [source build](../../docs/installation.md) with Reduce and `DOCKING_BUILD_POSE_REFINER=ON` and the [CPU dependencies](../requirements-cpu.txt). From the repository root, choose a fresh output path for each command.

```bash
query=(--receptor benchmarks/structures/3PTB.cif --chain A
       --ligand benchmarks/components/BEN.cif
       --center -1.759 14.461 16.916 --size 20 20 20)

./bin/docking plumbline leyden "${query[@]}" --out build/leyden.sdf
./bin/docking plumbline sprit "${query[@]}" --out build/sprit.sdf
./bin/docking plumbline lugwall "${query[@]}" --out build/lugwall.sdf
./bin/docking plumbline lanyard "${query[@]}" --out build/lanyard.sdf
```

The SDF contains up to nine ranked poses. The command reports the candidate count, selected indices and parameter count. Sprit runs a single search. Leyden, Lugwall and Lanyard pool three searches before ranking. Run `./bin/docking plumbline --help` to list all the [measured configurations](__main__.py). The [protocol](PROTOCOL.md) gives the underlying commands.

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

For the 2,229 sites defined by a different ligand, Leyden recovered 974 valid first poses and GNINA default recovered 816. The difference is 7.09 percentage points per case and 4.24 points with equal weight for each receptor group. Leyden gained 360 cases and lost 202. [Paired comparisons](galvani/evidence/paired.csv)

A [receptor audit](evidence/site-overlap.json) flagged 12 cases with an atom within 0.4 Å of a reference-ligand atom. Six overlaps involved protein residues. Two receptors retained FAD as a cofactor at the box center. It contributed to the original steric penalty. [Repeating those predictions](evidence/clearance/report.json) with FAD excluded changed no hits in any of the 13 affected profiles. Omitting all 12 cases leaves Lanyard ahead 1,208 to 1,062. The main results keep them all. [Audit procedure](PROTOCOL.md#reference-ligands-in-the-receptor-file)

## What drives recovery?

On the same search candidates, with all coordinates fixed, fitting just 16 weights increased geometric recovery from 1,784 to 2,549 on 11,965 external validation cases. The 367-term equation reached 3,610. [The controlled comparisons](VALIDATION.md) separate the effects of chemistry, data volume, search and pose selection. Validation measures geometry alone.

The [pilot](evidence/pilot.csv.gz) compared scores on a shared search. Unmodified search order recovered 434 valid first poses, the 45-coefficient equation 693, the 89-coefficient equation 794 and the 367-coefficient equation 893. The fitted commands also protect against severe clashes. The timed reruns of the latter two equations reproduced all 5,544 first-pose digests and decisions.

## Does the lead depend on seeing the same ligands in training?

The [training roster](../box/training/roster.jsonl.gz) excludes all 2,437 benchmark PDB identifiers. The same ligand can still occur in another structure. After excluding queries whose heavy-atom graph appeared in training, Leyden recovered 1,111 of 2,547 poses and GNINA default recovered 935.

Among the 781 cyclic queries with a ring and linker topology absent from both training and validation, Leyden recovered 359 poses and GNINA 267. These [subsets](PROTOCOL.md#ligand-overlap) measure overlap with our own data. Related proteins and similar compounds can remain. GNINA has its own training history.

## Check the results

To explore the results offline, run `python -m benchmarks.plumbline.landfall build/landfall.html` and open the file in a browser. [Landfall](landfall.py) checks the timing and accuracy records before it builds the chart. Choose a benchmark, a parameter limit and a recovery measure. Select any two methods to see how many cases each recovered that the other missed. The chart includes [Trim 0.17](PROTOCOL.md#verify-the-trim-baseline) with the same box-only inputs. It stores only aggregate results.

[Reproduction commands](PROTOCOL.md) · [Search and scoring settings](evidence/clock.json) · [Conformer runs](evidence/compass.json) · [Independent controls](https://github.com/slavanaprienko/docking-benchmarks/tree/22d906913bda78f3acb4683bff71ac641838d981)

```bash
python -m benchmarks.plumbline.report --check
python -m benchmarks.plumbline.galvani.comparison --check
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.standings "$E"/{clock,compass,fairway,guard,headland,wherry,estuary,breakwater,leyden}
python -m benchmarks.plumbline.compare "$E"/{clock,compass,fairway,guard,headland,wherry,estuary,breakwater,leyden}.csv.gz --against 'GNINA default'
python -m benchmarks.plumbline.changes 'GNINA default' leyden/first "$E/leyden.csv.gz" --family PoseBusters
python -m benchmarks.plumbline.stability
python -m benchmarks.plumbline.validation calibration
python -m benchmarks.box.audit
python -m unittest docking.plumbline.test_plumbline benchmarks.plumbline.test_fit
```

The scripts check the roster, the first-pose criterion and the link between each timed command and the pose it produced. The score files contain the RMSD, all 20 checks and the digest of the pose. The comparison reports paired differences over 10,000 bootstrap samples of receptor groups within each benchmark.
