# Which physical terms could change the first pose?

**Better scoring made the biggest difference.** On 3,521 training cross-docks, refitting the score with surface contacts, polar geometry and local protein response added 156 correct first poses on balance. A third search with an alternate starting shape had added 82. The [paired comparison](#how-much-did-each-change-buy) separates what changed at each step.

**The next change depends on what went wrong.** For small ligands, Truss often put the right shape in the wrong orientation. For large rings, the predicted shape itself usually missed by more than 2 Å. These conclusions come from a [geometric analysis of Truss](#how-far-can-a-rigid-move-take-us) and an independent check of the candidates saved by an earlier model on the same training cases.

I tested two ideas on saved poses. A requirement that each atom match just one partner had little effect. A small score for displaced water was more promising than explicit bridge selection. The [matched training runs](rivet/README.md) and [comparison of pairs of orientations](rivet/ORIENTATION.md) suggest using the next 16 coefficients to test whether several independent searches agree on the same chemical contacts.

This review covers empirical and statistical scoring functions, physical rescoring and pose benchmarks through December 2026. I searched for docking power, cross-docking, interaction potentials, desolvation, directional contacts, receptor response, ligand strain, conformational entropy and ring sampling. I used full papers where available and indexed abstracts for some publisher-restricted articles. It is a targeted review. No search can establish that every scoring paper has been read. The [reading list](READING.md) gives a source and a design implication for each line of work.

## Start with the miss

All results here come from Headwaters 1.0 **training**. The engine receives a receptor, one unbound query conformer and an axis-aligned search box. It never receives a reference ligand or the experimental pose. Each check example belongs to a protein group excluded from its fit. When we train a second stage, its training predictions also exclude the outer check fold and its purge cases. The original test and benchmark panels play no part in this comparison.

### How far can a rigid move take us?

[Gnomon](gnomon.py) took the first pose Truss had already submitted on each training fold. After recording that prediction, we used the experimental coordinates to answer two questions. Would moving the ligand to the correct center put it within 2 Å? If that failed, would a rotation about the center suffice? Internal coordinates stayed fixed. These are ideal alignments using the answer. They tell us whether the predicted shape can fit. They cannot tell us whether the search found the right placement or whether a transformed pose would pass the physical checks.

| Truss first-pose errors | Groups with misses | Misses | Already within 2 Å but invalid | Translation sufficient | Also needs rotation | Shape still outside 2 Å |
|---|---:|---:|---:|---:|---:|---:|
| **All cross-docks** | **63** | **1,387** | **6** | **141** | **737** | **503** |
| Jade succeeded on the same case | 34 | 137 | 1 | 22 | 86 | 28 |
| At most 17 heavy atoms | 16 | 219 | 0 | 23 | 196 | 0 |
| Positive net formal charge | 8 | 56 | 1 | 1 | 44 | 10 |
| At least nine movable bonds | 26 | 230 | 0 | 26 | 69 | 135 |
| Over 45 heavy atoms | 6 | 49 | 2 | 5 | 2 | 40 |
| Ring of at least eight atoms | 2 | 49 | 0 | 1 | 1 | 47 |
| More than 20% through 40% exposed | 15 | 145 | 0 | 16 | 39 | 90 |
| More than 3 Å from the box center | 42 | 341 | 1 | 36 | 187 | 117 |
| **All redocks** | **88** | **242** | **2** | **17** | **111** | **112** |

The categories in each row are exclusive. Rows overlap. Translation removes the squared distance between heavy-atom centroids from the squared symmetry-aware RMSD. We then used RDKit's best proper rigid alignment with equivalent terminal groups and no reflection. All 4,469 poses could be evaluated. The [recount](diagnostics.py) checks the group totals against the original paired training record.

**Orientation is the first priority.** A rigid move alone could put 878 of 1,387 cross-docking misses within 2 Å. Among the groups with misses, the mean fraction was 62.2% with a 95% group bootstrap interval of 53.6–70.5%. For the 137 cases Jade recovered and Truss lost, that fraction rose to 108/137 by count and 77.7% by group [65.7–88.1%]. A control that keeps the incumbent when the new contacts provide little evidence is worth testing.

For small ligands, the median residual after alignment was 0.62 Å. All 219 missed shapes fit within 2 Å, including 186 whose centroids were already within 2 Å of the experimental center. Small molecules are easier to superimpose by construction. The candidate check below provides stronger evidence that many of these placements can also be found without the answer.

**Rings need a different test.** Forty-eight of 49 misses with a large ring came from one protein group. The remaining group had a single example. Both this imbalance and the limited number of distinct ligands make the pooled figure unsuitable as a general estimate for macrocycles. Without restricting the data to rings, 135 of 230 flexible-ligand misses still failed after ideal rigid alignment. The corresponding redocking results also point toward a need for better conformations.

**Check apparent charge effects within proteins.** Among positively charged queries, the predicted pose buried at least 20 Å² more estimated surface than the experimental pose in 24/56 misses and 8/127 hits. That 36.6-point gap shrank to 2.6 points when each of the five groups with both hits and misses counted equally. The direction even reversed for one group. A weaker directional hydrogen-bond score was equally common in misses (46/56) and hits (105/127). Simply increasing charge or hydrogen-bond weights has weak support. Test whether a buried charge has a compatible partner and whether the correct pose can retain a water.

For experimental positions over 3 Å from the center, 223/341 misses moved at least 1 Å closer to the box center, compared with 9/245 hits. The diagnostic shares coordinates with the error measure, so some difference is inevitable. The controlled [box-weight experiment](#open-pockets-and-off-center-poses) below addresses what happens if we turn that preference down.

### Did the search already find a valid alternative?

Optic, an earlier three-search model, saved alternatives we could verify. Its first pose passes all checks and falls within 2 Å of the experimental pose in 2,098 of 3,521 cross-docks. We work with a fixed list of up to nine refined alternatives. The raw search pool is larger and precedes pose averaging and correction. Truss uses six searches, so this table does not measure its candidate recall.

| Training cases | Cases | Correct first | Valid alternative among nine, first wrong | No valid pose among nine, raw geometry within 2 Å | Neither |
|---|---:|---:|---:|---:|---:|
| All cross-docks | 3,521 | 2,098 | 753 | 412 | 258 |
| At most 17 heavy atoms | 433 | 211 | 165 | 53 | 4 |
| 18–25 heavy atoms | 981 | 627 | 220 | 106 | 28 |
| 26–34 heavy atoms | 1,385 | 886 | 269 | 168 | 62 |
| 35–45 heavy atoms | 665 | 368 | 93 | 71 | 133 |
| Over 45 heavy atoms | 57 | 6 | 6 | 14 | 31 |
| 9–12 movable bonds in the search | 416 | 199 | 74 | 80 | 63 |
| A ring of at least eight atoms | 49 | 0 | 0 | 1 | 48 |

Only the five atom-count rows partition all examples. The last two rows overlap other rows. The final column includes cases with no near-native raw geometry and no valid refined option. A pose sometimes crosses the 2 Å boundary during refinement. We therefore classify the refined list first. A raw geometric hit can still have a physical defect. [Measurements](faultline.py) and [accounting](soundings.py).

**What to change first.** A better selector could address 165 of 222 small-ligand misses without changing a single coordinate. Another 53 small-ligand misses call for checking which poses survive selection and refinement. Small ligands may fit the same site in several ways. The score should distinguish which end of the ligand makes the right contacts. In contrast, a better selector alone cannot recover any of the 49 large-ring cases from this list.

## Open pockets and off-center poses

The following two diagnostics use experimental positions **after prediction**. Neither value is an input to a fit or a prediction. Centers refer to the arithmetic mean of the ligand's heavy atoms. Exposure means the fraction of those atoms with no receptor atom within 4.5 Å.

| Experimental position | Correct first | Pooled rate | Within-group difference from other cases | Groups with enough examples |
|---|---:|---:|---:|---:|
| Center within 1 Å of box center | 695/944 | 73.6% | +10.9 points | 33 |
| More than 3 Å through 5 Å away | 215/520 | 41.3% | −22.0 points | 30 |
| More than 5 Å away | 26/66 | 39.4% | −26.2 points | 10 |
| At most 5% exposed | 1,616/2,490 | 64.9% | +14.8 points | 29 |
| More than 5% through 20% exposed | 381/776 | 49.1% | −12.8 points | 30 |
| More than 20% through 40% exposed | 101/245 | 41.2% | −16.3 points | 8 |

The last comparison in each row gives equal weight to protein groups with at least three cases inside and three outside the category. For the 3–5 Å category, the paired group bootstrap interval is −33.0 to −11.2 points. For the 20–40% exposure category, it spans −35.1 to +4.9 points. These are observational comparisons. Ligand size, flexibility, pocket shape and displacement can vary together.

[Leeward](leeward.py) changes six explicit box-position coefficients during ranking. It keeps the input, search, movement and other ranking terms fixed. These tests use the original three-search energy before Optic. All outcomes in this table measure geometry only.

| Multiplier | Within 1 Å of box center, 944 cases | Over 3 Å away, 586 cases | All 3,521 cases | Protein-group mean |
|---|---:|---:|---:|---:|
| 0 | 605 | 269 | 2,006 | 56.87% |
| 0.5 | 674 | 258 | 2,109 | 59.36% |
| 1 | 694 | 236 | 2,091 | **60.48%** |
| 1.5 | 691 | 204 | 2,006 | 59.21% |

Removing the direct preference helps off-center poses at the expense of many central poses. The original weight wins on the primary group average. Even with zero explicit ranking weights the box still guides search. A sensible test is to locate the buried part of each *predicted* pose from the protein contacts and see whether it belongs near the box center. We tried this in Trellis. Its placement terms alone reduced six-search geometric recovery from 61.69% to 60.71%.

## What we have already measured

The research code includes more terms than the frozen model. In Truss, 357 coefficients describe the original types of contacts, geometry and strain. Another 144 describe ligand surface contacts, 58 describe polar interactions, 34 estimate local protein response and 16 describe contact pairs. These 609 terms score the candidate poses. A separate local correction uses 306 coefficients. The final comparison of up to five orientations uses 84. The [frozen coefficients](../../docking/keystone/truss.json) list the terms.

We also tested receptor-side surface area, putative water sites, additional force-field strain terms, electrostatic shielding and motion descriptors. Those comparisons remain in the research code. None contributes fitted values to Truss.

| Physical idea | Existing approximation | Missing distinction |
|---|---|---|
| Packing and repulsion | [Radial search](../../docking/tributary/native/field.hpp) and [contact score](../../docking/tributary/native/contacts.hpp) with typed distances, steric overlap and local crowding | A wall along one side can make many contacts. Contacts from opposing sides can constrain the pose more tightly. |
| Polar interactions | [Directional donor and acceptor geometry](../../docking/keystone/key.cpp), competition with intraprotein hydrogen bonds, burial and unsatisfied sites | Two strong pairs can compete for one site. Independent, separated contacts can determine a unique orientation. |
| Desolvation | [Ligand contact area](../../docking/keystone/skin.cpp), [protein contact area](../../docking/keystone/intaglio.cpp), [putative water sites](../../docking/keystone/lagoon.cpp) and [partial ligand charges](../../docking/keystone/sites.py) | A charge in a dry site should incur a different cost from one at the solvent boundary. Water displacement and retaining a bridging water have different consequences. |
| Ligand strain | Search torsions, clashes and [heavy-atom MMFF terms](../../docking/keystone/fret.py) | Relative cost of a ring conformation in solution and loss of mobility of a bound side group. |
| Receptor strain | [Local side-chain rotations](../../docking/keystone/key.cpp) weighted by lost contacts, clashes and displacement | Concerted rotamers, retained waters, protonation coupled to binding and larger protein motion. |
| Confidence | [Support from nearby poses](../../docking/rapids/ford.py), [local perturbations](../../docking/keystone/resonance.py) and [orientation comparisons](../../docking/keystone/filament.py) | Repeated search visits can reflect the optimizer. They do not measure a thermodynamic population. |

A constant for molecular weight, rotatable-bond count or formal charge adds exactly the same value to all poses of one ligand. It cannot change their order in an additive score. The useful variables depend on **which atoms** are buried, which torsions are pinned and which contact is lost when the ligand moves. This distinction matters when borrowing terms from [LUDI](https://doi.org/10.1007/bf00126743), [ChemScore](https://doi.org/10.1023/A:1007996124545) or other affinity models.

## What we built from the papers

### Multiple contacts and directional enclosure

[Glide XP](https://doi.org/10.1021/jm051256o) describes nonpolar enclosure and polar interactions in enclosed environments. [HYDE](https://doi.org/10.1007/s10822-012-9626-2) links dehydration to hydrogen bonding. [Rosetta's hydrogen-bond potential](https://doi.org/10.1021/ct500864r) distinguishes geometry as well as distance. These ideas motivate tests of nonadditivity. None of the cited results measures the improvement in our pipeline.

[Trellis](../../docking/keystone/trellis.cpp) adds five groups of observables. All have transparent geometric definitions. We refit an empirical score on each fitting fold, then ran its check-side ranking on the same searches. Six searches produced about four million candidates across both tasks. Each comparison below includes the original energy and motion model. The 16-term blocks use 931 fitted values in total. The ranking stage here has no subsequent orientation selector.

| Extra observables | Added values | Geometric hits | Group mean | What they measure |
|---|---:|---:|---:|---|
| Control | 0 | 2,128 | 61.69% | Original score refitted |
| Enclosure | 16 | 2,125 | 61.72% | Directional balance and three-dimensional spread of surrounding contacts |
| Polar site capacity | 16 | 2,128 | 62.61% | Fractional sharing when several partners compete for a donor or acceptor |
| Paired anchors | 16 | 2,122 | 62.31% | Separation, direction, shared sites and support from different residues |
| Site capacity and anchors | 32 | 2,111 | 62.61% | Interaction between competition and orientation |
| Contacted core and free ends | 16 | 2,124 | 61.41% | Unequal support on opposite sides of a rotatable bond |
| Location of the buried core | 20 | 2,118 | 60.71% | Distance from the box center to different contact-weighted centroids |
| All terms | 84 | 2,091 | 60.71% | Combined fit |

The polar competition term divides a proposed bond's weight by the larger fractional demand on its two endpoints when that demand exceeds capacity. This caps total occupancy at either end while allowing weak partial contacts. The paired terms describe how strongly **two independent contacts together** constrain the ligand. The model assigns a penalty or reward from training data. These terms are proxies for geometry rather than energies in kcal/mol.

### Intact rings at matched search effort

[Holcomb and colleagues](https://doi.org/10.1017/qrd.2022.18) allow macrocycles to move using a closure force. Our first test uses intact rings throughout. [Chaplet](../../docking/keystone/chaplet.py) samples the isolated query with [ETKDGv3](https://www.rdkit.org/docs/source/rdkit.Chem.rdDistGeom.html), minimizes the conformers using [RDKit force fields](https://www.rdkit.org/docs/source/rdkit.Chem.rdForceFieldHelpers.html) and selects conformations with different internal distances that the docking engine's rotatable bonds cannot change. The matched control uses the same extra search seeds and number of starts with the original geometry. Failed embeddings stay in the denominator.

| Search on 49 large-ring cross-docks | Best candidate within 2 Å | Median best RMSD | First pose within 2 Å |
|---|---:|---:|---:|
| Three original searches | 1 | 3.53 Å | 0 |
| Additional starts with the same shape | 1 | 3.52 Å | 0 |
| Additional intact ring shapes | **15** | **2.33 Å** | **3** |

The 49 cases cover only 11 input molecules in two protein groups. The ring threshold includes medium rings. No candidate came within 1 Å. The [physical checks](circlechecks.py) confirmed all three first-pose hits. They were applied to the first pose of every method on every case in this subset. We measured only the geometry of the remaining raw candidates. On the 12 redocks, extra shapes increased candidate coverage within 2 Å from zero to three and valid first poses from zero to one. This experiment used the three-search control. Truss did not use these extra ring shapes. [Generation](chaplet.py) and [evaluation](circlet.py).

### Motion and solvent

A pose may pack closely because it binds well or because the optimizer wedged it into a narrow crevice. [Lee and colleagues](https://doi.org/10.1002/prot.21844) studied conformational freedom in rescoring. [Procacci](https://doi.org/10.1002/jcc.24397) examined entropy approximations for binding. [Bellows](../../docking/keystone/bellows.py) measures how contacts restrict translation, rotation and torsion. It treats contacts as local springs and measures the constrained directions, volume and relief of pressure. The 48 values are dimensionless geometric proxies. They do not measure thermodynamic entropy.

A buried charge can lose favorable interactions with solvent. Both the ligand and receptor pay this cost. [Morreale and colleagues](https://doi.org/10.1002/prot.21269) treat the two sides separately. We made [Tidepool](../../docking/keystone/tidepool.py) to compare direct electrostatics and estimated changes in shielding. It uses heavy-atom neighbors within 10 Å, approximate ligand charges, protein charge proxies and 32 summary values. The descreening integral draws on [Hawkins and colleagues](https://doi.org/10.1016/0009-2614%2895%2901082-K). Its saturation function draws on [Onufriev and colleagues](https://doi.org/10.1002/prot.20033). We used local approximations with fixed radii and scaling. A full MM-GBSA calculation would also require a consistent molecular mechanics force field and a defined surface-area model.

[Loch](loch.py) tests those signals on the same six-search lists. Its outcome is the geometric group mean on the cross-docking training folds. Each column uses the same objective across rows. Pairwise fits compare pairs of poses. The first column compares each challenger only with the incumbent. We varied which terms the selector can use.

| Terms for the selector | Fitted values including the rest of the engine | Challenge first, up to 5 | Pairwise, up to 9 | Ridge, up to 5 |
|---|---:|---:|---:|---:|
| Common terms and surface patches | 957 | 61.54% | 61.47% | 61.72% |
| Add a subset of motion terms | 969 | 61.44% | 62.09% | 61.71% |
| Replace patches with all motion terms | 995 | 61.63% | 62.25% | 62.30% |
| Add 16 pair electrostatic terms to the first row | 973 | 60.38% | 61.42% | 61.72% |
| Add all 32 solvent terms to the first row | 989 | 60.50% | 61.84% | 61.72% |
| Motion and solvent with the larger surface vocabulary | 1,079 | 62.14% | 61.45% | 61.89% |

Motion helps in some fits. The best group mean here is below the 62.47% obtained by refitting the earlier surface selector on the same type of six-search lists. The charge terms hurt the first-choice comparison and help one pairwise fit. These results give little reason to include this particular solvent approximation in a frozen model. They leave open the possibility that explicit competition between a direct bond and a water bridge would help. [Forli and Olson](https://doi.org/10.1021/jm2005145) and [PlaceWaters](https://doi.org/10.1371/journal.pone.0269072) offer two ways to model that competition. [Nittinger and colleagues](https://doi.org/10.1007/s10822-019-00187-y) found that locating waters and predicting the energy of displacing them can be very different problems.


## How much did each change buy?

These are **valid first poses within 2 Å** on the five purged Headwaters training folds. We compared each stage to the preceding row on the same 3,521 cross-docks. Each protein group has equal weight in the main column. The last column resamples the 92 groups in pairs with replacement, 10,000 times. A positive number favors the lower row.

| Change in order of application | Group mean | Hits | Gained | Lost | Change in points, 95% interval |
|---|---:|---:|---:|---:|---:|
| Jade, two searches | 56.76% | 1,846 | 0 | 0 | Baseline |
| Add a third search with a low-energy starting conformation | 57.59% | 1,928 | 155 | 73 | +0.83 [−2.41, +3.69] |
| Refit the energy with surface, polar and local protein response terms | 60.32% | 2,084 | 256 | 100 | **+2.73 [+0.10, +5.35]** |
| Compare the first five refined orientations | 61.15% | 2,098 | 36 | 22 | +0.84 [−0.09, +2.19] |
| Go from three searches to six | 62.08% | 2,137 | 134 | 95 | +0.92 [−1.94, +3.60] |
| Use paired polar contacts in the compact score | **63.25%** | **2,134** | 46 | 49 | +1.17 [−0.19, +2.97] |

The biggest change was **what the engine measured on the same candidate poses**. Adding a conformer and a search together helped 82 cases on balance. Changing the score while keeping those three searches fixed added another 156. The selector contributed 14 at this stage. With the final paired-contact energy it contributed 19, gaining 33 and losing 14. The effects depend on their order. Repeating an experiment with a different starting score can change its result.

The last step illustrates why we record two averages. Pairs of contacts helped the group average while losing three pooled hits. Eleven groups improved and 13 declined. The rest tied. The interval includes zero. This experiment does not establish a general advantage of that term on its own. Across **all** changes from Jade to Truss, 38 groups improved, 10 declined and 44 tied. The mean rose 6.49 points, with a paired interval of +2.13 to +10.95. Omitting one group at a time left gains of 5.46 to 7.66 points. No interval here accounts for trying many designs on the same folds.

[Graft](graft.py) uses 1,015 coefficients with paired contacts and the orientation selector. [Truss](truss.py) uses 999. For 11 ligand atom classes the buried and exposed counts sum to a constant within one query. Five other columns describe impossible contact types. We verified those identities on every training candidate and fit the smaller equation directly, preserving the quadratic penalty for the retained variables. Truss matched Graft on all 4,469 binary outcomes in a new physical evaluation. The 609 score coefficients, 306 coefficients for a local correction and 84 coefficients for the final selection all count toward the limit. Geometry definitions, atom typing, search budgets, seeds and regularization choices are separate design decisions.

[Paired analysis](impact.py) · [Grouped counts](evidence/impact.json.gz) · [All 840 recorded comparisons](evidence/trials.csv) · [Recount the ledger](verify.py)

### Which part of the new score helped?

We can separate several terms on the original **two** searches. Each row compares two fits with the same training objective, regularization strength (0.03), searches, selection rule and final correction. Only the available measurements change. Both fits use the same purged training folds. We refit all the retained coefficients. Each row reports the net change in valid first poses and the change in percentage points when protein groups have equal weight.

| Term added | Already present beyond the original score | Cross-docks | Group change, 95% interval | Redocks | Group change, 95% interval |
|---|---|---:|---:|---:|---:|
| Polar geometry | None | +57 | −0.34 [−3.44, +2.08] | +3 | −2.10 [−4.94, +0.38] |
| Local protein response | Polar geometry | +20 | −0.06 [−0.54, +0.40] | +7 | +0.79 [−0.48, +2.53] |
| Ligand contact surface | Polar geometry | +95 | **+1.06 [+0.25, +1.89]** | 0 | −0.69 [−2.11, +0.55] |
| Ligand contact surface | Polar geometry and response | +80 | **+1.54 [+0.58, +2.55]** | −6 | −1.59 [−3.92, +0.36] |
| Local protein response | Polar geometry and surface | +5 | +0.42 [−0.11, +1.13] | +1 | −0.11 [−1.23, +0.89] |

The clearest cross-docking effect came from measuring **which parts of the ligand surface actually touch the protein** when the score could already evaluate polar contacts. In the fourth row, 25 protein groups improved, nine declined and 58 tied. There is little support here for spending most of the next CPU budget on more receptor movement. The smaller redocking differences often ran the other way.

There is a useful limit to this conclusion. The surface-only fit had a geometric screen, with 97 extra hits but a −0.09 point group difference. It did not have a full physical evaluation. The data establish a gain for adding surface information to a polar score on cross-docks. They leave the value of the surface term by itself uncertain.

These are retrospective comparisons of saved [polar](energy.py) and [surface](shoal.py) fits. Run [the contrasts](contrasts.py) with `python3 -B -m research.keystone.contrasts`. The printed differences also include the joint effect of the third search and the refit. Trying multiple related variants makes the intervals descriptive.

## Which failures remain after the changes?

These are overlapping subsets of the same cross-docks. The first four rows use only input properties. The last three use the experimental pose **after** prediction to explain the results. Never use the latter to choose a method for a new case.

| Subset | Protein groups | Jade | Truss | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| At most 17 heavy atoms | 24 | 201/433 | 214/433 | 37 | 24 |
| More than 45 heavy atoms | 7 | 7/57 | 8/57 | 2 | 1 |
| Ring of eight or more atoms | 2 | 0/49 | 0/49 | 0 | 0 |
| Positive net formal charge | 8 | 129/183 | 127/183 | 12 | 14 |
| Center more than 5 Å from box center | 22 | 22/66 | 24/66 | 6 | 4 |
| More than 20% through 40% exposed | 15 | 67/245 | 100/245 | 36 | 3 |
| More than 40% exposed | 2 | 0/10 | 0/10 | 0 | 0 |

The small-ligand result is mixed. Its pooled count rose, while its group average fell 1.46 points, with an interval from −12.46 to +7.21. For positively charged ligands the group change was −4.38 [−13.59, +2.42]. Neither establishes a regression for a chemical class. Exposure is more encouraging. The 20–40% subset gained 9.33 points by group [+2.38, +18.00] and still missed 145 cases. Correcting for solvent should reward the right pattern of exposed and buried atoms, without blindly rewarding deeper poses.

## What happened when we fitted the next terms?

Two training studies used the same older, three-search pose lists. We verified all 4,469 original choices, removed a block of 16 measurements from the selector and compared replacements with both the original and the reduced model. These experiments followed the freeze and did not change Truss.

- **Rivet** assigned each protein contact site to at most one ligand atom. It gained 20 correct cross-docks against Optic and lost 17. Letting several ligand atoms claim one site produced exactly the same total, with a slightly higher group mean. A count of independent contacts by itself leaves many poses indistinguishable.
- **Dewpoint** predicted water positions from receptor geometry alone. Eight terms for which sites a ligand occupied or excluded gained 24 and lost 15. Against the control that simply removed 16 terms, the group change was +0.11 points [−0.14, +0.36]. Explicit competition between a direct bond and a water bridge lost 11 hits relative to occupancy alone.
- **An easier switch** changed 213 first choices but lost 14 hits on balance. A perfect choice between the incumbent and the best challenger would recover up to 2,456 training cross-docks. Reordering all five could reach 2,750. Both are diagnostic upper bounds. Another 101 cases had a valid candidate only in positions six through nine.

The crucial comparison uses **Truss's actual misses**. Of the 137 training cross-docks that Jade got right and Truss lost, the older search already had a valid candidate in five for 121 and in nine for 123. In the broader set of 1,387 Truss misses, it had a valid candidate in nine for 758. It did so for 165 of the 219 small-ligand misses but for only 77 of 230 flexible-ligand misses. These are separate lists from a different search. The [matched analysis](rivet/README.md) shows how far an alternative strategy could reach.

## Which measurements tell two orientations apart?

We found 410 training cross-docks in the older Optic lists where two poses had nearly identical shapes and centers, yet one passed all checks within 2 Å while the other missed by over 3 Å. The single candidate score favored the better pose in 73.4% of these comparisons by protein group. Simply counting nearby candidates gave 73.8%. **Weighting nearby candidates by score gave 86.1%.** This describes 626 pairs across 34 groups. Optic already used the weighted vote to construct its shortlist, so this statistic cannot predict the gain from adding that term.

For the 166 small ligands with a qualifying pair, the weighted vote gave 70.6% and the candidate score gave 71.4%. Among the 134 Truss misses with such a pair, the vote gave only 55.9%. On these difficult pairs, a useful question is whether visits to the same location agree on which ligand atoms face which protein atoms. [Ruvinsky and Kozintsev](https://doi.org/10.1002/jcc.20246) distinguish angular and positional freedom. [Chang and colleagues](https://doi.org/10.1002/jcc.20936) compare visit counts and local sampling. The [full comparison](rivet/ORIENTATION.md) reports controls, intervals and results for the cases Truss lost to Jade.

## What to test next

1. **Get a different orientation into contention.** Two orientations can fill the same volume. Map favorable positions for several chemical probes in the receptor alone. Then compare which sites each pose fills, including lost opportunities if the ligand is reversed. Give one slot on the shortlist to the best distinct interaction pattern from that map. Compare it with an extra search from the original geometry, with a shape-only map and with ordinary spatial diversity on the same raw poses. [GRID](https://doi.org/10.1021/jm00145a002), [FTMap](https://doi.org/10.1093/bioinformatics/btp036), [fragment hotspot mapping](https://doi.org/10.1021/acs.jmedchem.5b01980) and [interaction fingerprints](https://doi.org/10.1021/jm030331x) motivate distinct pieces of this test. Rivet used atom contacts after selection. It did not look for preferred positions before search.
2. **Test water displacement earlier in scoring.** On the same candidates, compare the eight occupancy terms with a control using surface burial alone. Separate replacement of a predicted water by a compatible polar atom from displacement by carbon. Check how much the signal changes with small perturbations of the inferred water positions. Fit the difference relative to the empty pocket. [3D-RISM](https://doi.org/10.1002/jcc.26406) motivates the location test, and [Frag2Lead](https://doi.org/10.1021/acs.jcim.5c02352) suggests checking whether the effect varies by protein. The simple bridge test gives little reason to spend more on enumerating waters first.
3. **Generate ring shapes first, then rank them.** Make the intact-ring experiment a controlled addition to the six-search method. Compare with equally many starts on the original query. Separate relative solution strain of the ring, strain introduced by placement and the cost of pinning flexible substituents. Report sampling, valid first pose and time. The present ring result is concentrated in very few examples. A larger training sample is needed before fitting ring-specific parameters.
4. **Make the score less dependent on the box center.** Find candidate subpockets from the receptor alone, then compare an orientation with the nearest chemically compatible subpocket. Reward matching polar and nonpolar sites while allowing a ligand end to point into solution. Include a volume-matched control. Evaluate central and off-center poses after prediction. Reducing all center weights already traded central successes for off-center successes.
5. **Only add specialized terms where the data support them.** Test [aromatic offset](https://doi.org/10.1111/cbdd.13084), [halogen directionality](https://doi.org/10.1186/s13321-016-0139-1) and [metal coordination](https://doi.org/10.1021/ci500209e) on enough independent protein groups before allocating additional coefficients. The mere presence of a metal or halogen does not demonstrate that a specific bond is missing.

## What I would fit next

**Armillary** is the proposed test of agreement about chemical sites. To stay at 999 coefficients, replace the 16 paired-contact terms in the six-search candidate score. They helped some groups but lost three pooled hits. The allocations below describe separate tests. We have only tested related ideas in the three-search selector. None has been fitted as a replacement in the six-search score.

| Experiment | Sixteen coefficients to try | Why two poses of the same ligand would score differently |
|---|---|---|
| **Chemical probe sites** | For each of four probe types, measure matched sites, missed buried sites, agreement across separate searches and the score gap to the best alternative with a different contact pattern. The probes distinguish donors, acceptors, ionic partners and apolar groups. | A reversed ligand can touch the same region while satisfying fewer independent sites. Form the map from the protein alone. Allow an ionic match only with opposite charge. [MotifScore](https://doi.org/10.1186/1471-2105-11-298) and [pharmacophore matching in DOCK](https://doi.org/10.1021/jp506555w) suggest complementary tests. |
| **Hydrogen bonds and water** | For each of four site types, count direct bonds, plausible single-water bridges, displaced internal partners and buried unsatisfied sites. Distinguish neutral donors and acceptors from cations and anions. | One orientation can retain an existing bond while a competitor must break it. Account for the receptor alone first. A water cannot be both displaced and retained. A direct bond and its alternative bridge cannot both collect credit. [Hydrated docking](https://doi.org/10.1021/jm2005145) |
| **Aromatic and charged contacts** | Four terms for each of displaced parallel rings, edge-to-face pairs, cations over a ring and the reverse protein–ligand assignment. Use separation, lateral offset, angular alignment and exposure for each. | A flat aromatic group can sit edge-on or face-on at nearly identical atom-pair distances. Test whether charge geometry helps on positives without harming neutral compounds. [Aromatic contacts](https://doi.org/10.1111/cbdd.13084) and [cation–π context](https://doi.org/10.1039/c7sc04905f) |
| **Local polarization** | For four fixed atom classes, compare the change in squared field parallel and perpendicular to the local bond in buried and exposed sites. | In the leading induced-dipole approximation the energy depends on the squared electric field. Exclude self terms, damp close contacts and subtract the isolated partner's contribution. Fit against a matched control with the same fixed charges and distances. This is a proxy for polarization. [Bond polarization](https://doi.org/10.1039/d0ra01483d) and [electronic structure](https://doi.org/10.1039/d0cp00376j) |
| **Surface curvature** | Divide apolar and polar contact area into four curvature classes on each partner. | Flat and concave surfaces can bury equal areas with different solvent exposure. Compare with the existing surface patch score at identical total area. [Cyscore](https://doi.org/10.1093/bioinformatics/btu104) studied affinity. The pose-ranking effect is open. |

I would start with the probe map. First score each raw pose using the common 593 terms. Use that same preliminary score to identify competing orientations and their contacts before fitting the new block. Hold the 593 coefficients fixed and fit only 16 residual terms. Generate the training inputs for that fit with the case and outer check fold excluded. Use one copy of the 593 coefficients at prediction time. This avoids a circular score and keeps the full engine at 999 fitted values. Compute support across the other searches, allowing a repeated contact from a single search to count once. Retain the current spatial vote downstream. Compare the current 16 terms with dropping the block, counting atom pairs and matching probe maxima. Check robustness to shifts of the map and duplicated poses. Measure how often a reversed pose loses to the correct orientation **and** how often a formerly correct pose loses. Report the average across protein groups as primary. Small and charged ligands are diagnostics.

For each change, hold the candidate set fixed for the scoring test. Then spend equal CPU time on a new search and a baseline search. Keep the five purged training folds and repeat all normalizations and fits inside each fold. Count every failure. Freeze a single candidate and its decision rule before validation. These proposals do not change the frozen Truss model.
