# Can a better contact rule fix the wrong first choice?

**Neither of the two new rules produced a large gain.** Constraining each protein site to one ligand partner gained three cross-docks on balance. Allowing partners to share a site gained the same three. The simpler model of water displacement gained nine, while a more detailed model with competing water bridges lost two. We would keep the frozen [Truss](../README.md) model unchanged.

These experiments used the **five purged Headwaters training folds only**. We worked on Optic, the earlier three-search system, because its refined coordinates and its nested training lists were available. We recovered every one of its 4,469 original choices before trying new terms. The tests isolate how a final selector ranks existing coordinates. The results cannot tell us what a change to the six-search energy would do.

## Where did the older search already have an answer?

For each cross-dock Truss missed, we checked whether **a different search**, Optic, had saved a physically valid pose within 2 Å. Only the first two numeric columns below describe actual first choices. The last three use the answer to check alternatives. No docking score has access to this information.

| Truss errors on training cross-docks | Misses | Optic chose correctly | Valid option in Optic's first five | Valid option in nine | No valid option in nine |
|---|---:|---:|---:|---:|---:|
| All | 1,387 | 106 | 659 | **758** | 629 |
| Jade succeeded | 137 | 54 | 121 | **123** | 14 |
| At most 17 heavy atoms | 219 | 11 | 145 | 165 | 54 |
| Positive net charge | 56 | 10 | 43 | 47 | 9 |
| At least nine movable bonds | 230 | 15 | 69 | 77 | 153 |
| Ring of at least eight atoms | 49 | 0 | 0 | 0 | 49 |
| More than 3 Å from the box center | 341 | 14 | 117 | 143 | 198 |
| More than 20% through 40% exposed | 145 | 5 | 36 | 42 | 103 |

The rows overlap. The last two use the experimental position for analysis after prediction. In redocking, Optic chose correctly on 22 of Truss's 242 misses and had a valid alternative in nine for 125. Both tables depend on the archived training folds. The cases where Jade succeeded and Truss failed are useful for diagnosis. Conditioning a prediction on whether Jade succeeded would require the answer.

### Could the selector just switch more often?

Optic starts with a leading candidate and compares up to four challengers against it. The fitted rule subtracts a small cost whenever it switches. We [removed only that cost](switch.py) and kept the five scores, pose coordinates and all other coefficients fixed. That changed 213 first choices on cross-docks, gaining 43 hits and losing 57. Mean recovery across groups fell by 0.30 points (paired 95% interval −0.84 to +0.13). On redocking, it gained 17 and lost 11, a group change of +2.15 points (+0.02 to +4.81).

Changing that cost cannot reorder the challengers. This gives a useful upper bound. Even a rule that knew exactly when to switch could pick only the incumbent or the highest-scoring challenger. The other columns show what a perfect rule could select if it could reorder all five or all nine candidates.

| Training cases | Optic | No switching cost | Best of the two | Best of five | Best of nine |
|---|---:|---:|---:|---:|---:|
| 3,521 cross-docks | 2,098 | 2,084 | 2,456 | 2,750 | 2,851 |
| 433 small ligands | 211 | 213 | 292 | 355 | 376 |
| 183 positively charged ligands | 134 | 129 | 162 | 169 | 173 |
| 459 flexible ligands | 220 | 223 | 254 | 287 | 296 |
| 137 Jade successes lost by Truss | 54 | 52 | 104 | 121 | 123 |
| 948 redocks | 691 | 697 | 766 | 807 | 818 |

The first two columns are measured predictions. The three bounds use the answer. A useful next study would change **which alternative competes** with the incumbent. Selecting the strongest challenger by a different rule could reach cases a switching threshold can never recover. [Switch comparison](../evidence/switch.json)

## Which physical terms helped?

Each comparison uses the same five candidate positions at most. The original ranker has 83 inputs and a switch intercept. The upstream energy and local motion rules use another 915 fitted values. We removed 14 atom-type surface terms and two compressed-surface terms, then added the new terms. We also tried adding the terms to the full model, for 1,015 fitted values in total. Models share the [same objective](../choose.py), penalty and weighting. Candidates and weights for each fitting example exclude both its fold and the outer check fold. We sealed the choices before attaching the physical outcomes.

| Model | Fitted | Cross-docks / 3,521 | Valid ≤1 Å | Gained / lost | Cross group mean | Change in points vs Optic, 95% interval | Redocks / 948 | Redock group mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Optic | 999 | 2,098 | 917 | 0 / 0 | 61.155% | Baseline | 691 | 68.842% |
| Remove 16 terms | 983 | 2,096 | 914 | 16 / 18 | 61.329% | +0.175 [−0.076, +0.475] | 694 | 69.134% |
| Rivet, reusable sites | 999 | 2,101 | 916 | 18 / 15 | 61.435% | +0.280 [+0.017, +0.592] | 696 | 69.068% |
| **Rivet, unique sites** | 999 | 2,101 | 914 | 20 / 17 | 61.406% | +0.252 [+0.004, +0.555] | 698 | 69.826% |
| Rivet, add all 16 | 1,015 | 2,095 | 918 | 9 / 12 | 61.284% | +0.129 [−0.021, +0.314] | 695 | 69.772% |
| Dewpoint, occupancy only | 991 | 2,107 | 918 | 24 / 15 | 61.440% | +0.286 [+0.058, +0.577] | 693 | 69.101% |
| Dewpoint, independent contacts | 999 | 2,099 | 918 | 24 / 23 | 60.681% | −0.474 [−1.718, +0.295] | 693 | 69.125% |
| **Dewpoint, competing contacts** | 999 | 2,096 | 914 | 22 / 24 | 60.584% | −0.571 [−1.742, +0.087] | 692 | 69.092% |
| Dewpoint, add all 16 | 1,015 | 2,092 | 919 | 12 / 18 | 61.051% | −0.104 [−0.260, +0.023] | 691 | 68.808% |

Bold marks the two planned primary comparisons. Gains and losses refer to cross-docking against Optic. Intervals resample 92 cross-docking groups with replacement 10,000 times. We report extra digits to show small changes. These are development comparisons with no correction for trying multiple ideas.

### Rivet

[The site assignment plan](PLAN.md) tests whether the same protein atom receives credit too often. The [implementation](contacts.py) uses a distance preference, angular envelope and local receptor depth. It measures compatibility with donor, acceptor, charged and apolar sites. It compares a best match per ligand atom with a maximum-weight one-to-one assignment. Further terms describe unused buried sites, competition, direction, separation, ambiguity and sensitivity to small rotations. A single site per atom is an approximation, particularly for multivalent groups.

Unique assignment traded six gains for six losses against allowing reuse. Its group difference was −0.028 points [−0.109, +0.034]. Against simply removing the 16 earlier terms it gained 0.077 points [−0.073, +0.225]. Its change in pooled hits versus Optic by fold was −1, +4, +3, −2, −1. There was one net loss for small ligands and three for positive ones.

### Dewpoint

[The water plan](WATER.md) asks whether a polar group occupies a likely solvent site and whether a surviving water could mediate a contact. The [implementation](water.py) generates oxygen positions around receptor polar atoms in local coordinate frames. Steric checks exclude inaccessible positions. The method favors positions with a second protein partner and removes nearby duplicates. It uses no crystallographic waters or experimental pose. The eight occupancy terms estimate which probes a ligand replaces. Another eight describe direct and mediated interactions. A displaced water cannot bridge. The competing version also restricts each ligand atom and receptor site to one partner.

Occupancy alone gained 11 hits over removing the 16 original terms. Its group gain was only 0.111 points [−0.136, +0.362]. The same comparison with Optic gave pooled changes of 0, +4, +2, −1, +4 across folds. Adding the competing contacts to occupancy lost 11 hits and 0.856 points [−2.086, −0.115]. The primary version gained two cases overall in the second fold while its group average there fell by 2.75 points. Small groups matter. Neither this simple geometric construction nor the limited bridging model measures water free energies. The experiment cannot rule out a more accurate solvent model.

## Which measurements separate competing orientations?

We compared a valid pose against a clear miss for the same query. The [orientation analysis](ORIENTATION.md) includes a test in which both poses have nearly the same shape and center. The [plan](VERNIER.md) records how we defined this subset. It uses the same archived pose lists and the two measurement matrices above. It changes no predictions.

## Reproduce these checks

From the project root, run `python3 -B -m research.keystone.rivet.recount`. This checks the [Rivet ledger](../evidence/rivet.json.gz), [Dewpoint ledger](../evidence/dewpoint.json.gz) and [switch analysis](../evidence/switch.json) against the original group counts, source hashes and each other. It needs Python and NumPy.

To repeat the fits, use the training handoff and the archived intermediate files described in [the reproduction guide](../REPRODUCE.md). `TRAIN` must also contain the earlier Quartz `jasper` manifest and job list, `intersections.json`, the `tandem` matrices with their distance records, the `optic` fit and outer choices, the `dovetail`, `braid`, `splice` and `bank` evaluation records, the `faultline` strata and both first-pose score records used by Gnomon. The compiled CPU libraries, RDKit 2024.09.6, SciPy 1.13.1 and NumPy 1.26.4 were used. Set `OUT` to a new working directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for experiment in rivet dewpoint
do
    dest="$OUT/$experiment"
    python3 -B -m research.keystone.rivet.measure "$KIT" "$TRAIN" "$dest" --study "$experiment" --workers 1
    python3 -B -m research.keystone.rivet.fit "$KIT" "$TRAIN" "$dest" "$dest/choices.json"
    python3 -B -m research.keystone.rivet.evaluate "$KIT" "$TRAIN" "$dest" "$dest/choices.json" "$dest/summary.json"
done
python3 -B -m research.keystone.rivet.switch "$KIT" "$TRAIN" "$OUT/rivet/choices.json" "$OUT/switch.json"
```

The nested archives include 139,548 pose records, of which 27,754 were check-side alternatives. Different folds can produce overlapping geometries. Timing the added measurements alone on one local Apple Silicon CPU worker gave about 13 ms per archived case for Rivet and 25 ms for Dewpoint, including all outer and inner placements. Those figures exclude reading the source inputs and preparing the query. They are not command runtimes.
