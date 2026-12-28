# Quartz · choosing a pose on one CPU thread

**Choosing distinct orientations recovered 275 more experimental poses.** On 3,521 Headwaters cross-docks, [Fan](fan.py) found a physically valid match among its first nine predictions in **2,725** cases. Refining the nine highest-scoring poses recovered **2,450**. Both methods start from the same pool of up to 48 candidates and apply the same physical corrections.

Fan keeps Jade’s first pose. The best first-pose results still cluster around 57% when each protein group counts equally. **None of the 21 configurations met our 63% target.** We kept Jade as the reference and left the release unchanged.

We used the five purged **training folds** of Headwaters 1.0. Each fit excludes its check groups and the additional compounds removed by the split. We used the results to choose what to investigate. We ran no validation, test or external benchmark for Quartz. [Study plan](PLAN.md) · [Reproduction guide](REPRODUCE.md) · [Counts by protein group](evidence/folds.json)

## What a shortlist buys

Each prediction starts from a receptor PDB, one query conformer and the center and dimensions of the search box. The predictor sees no reference ligand or experimental pose. A hit needs a symmetry-aware heavy-atom RMSD of at most 2 Å and all 20 physical checks on that same pose.

| How we select up to nine poses | Before refinement | After refinement | Group mean after refinement |
|---|---:|---:|---:|
| Highest individual scores | 2,404 | 2,450 | 71.73% |
| Strongest support from nearby poses | 2,160 | 2,191 | 65.13% |
| **Strongest support, skipping similar poses** | **2,590** | **2,725** | **78.09%** |

The two support rules put the same pose first. Sorting the rest by support alone often uses several slots for one orientation. Fan skips any starting pose within 2.25 Å of one already selected, accounting for molecular symmetry. It retained an average of **6.78** orientations. It then averages nearby positions in translation, rotation and torsion space, takes a force step and corrects clashes. Distances between poses can change during refinement.

Against the refined individual-score list, Fan **gained 373 cases and lost 98**. Of 92 groups, 38 improved, 11 declined and 43 tied. The mean gain was **6.36 percentage points** (paired 95% interval **+1.98 to +10.68**). Holding the support order fixed isolates the spacing rule. It gained **12.96 points** (+7.66 to +18.19). On the 948 redocks, Fan recovered 786 cases against 766 for the refined individual-score list, a gain of 3.37 points across 145 groups (+0.16 to +6.91).

| First predictions considered | Valid cross-docks | Mean over 92 groups | Additional hits over Jade’s first pose |
|---|---:|---:|---:|
| 1 | 1,846 | 56.76% | 0 |
| 2 | 2,232 | 64.91% | 386 |
| 3 | 2,387 | 68.14% | 541 |
| 5 | 2,580 | 74.14% | 734 |
| 9 | 2,725 | 78.09% | 879 |

These are cumulative counts. Only the evaluator knows which pose matches the experiment. Across the five folds, the change from the refined individual-score list to Fan was −2.60, +7.25, +8.28, +7.78 and +10.79 percentage points. The first fold lost ground even as the overall mean rose. [Verified shortlist results](evidence/coverage.json) · [Paired group counts](evidence/paired.json)

## CPU choices

| Setting | Group mean | Valid first poses | Within 1 Å and valid | Mean seconds | 90th percentile, s |
|---|---:|---:|---:|---:|---:|
| First | 52.36% | 1,734 | 682 | 0.626 | 0.729 |
| Relay | 53.79% | 1,786 | 699 | 0.729 | 0.870 |
| Duet | 54.75% | 1,802 | 726 | 0.810 | 0.935 |
| Tide | 55.61% | 1,815 | 724 | 0.840 | 1.128 |
| Jade | 56.76% | 1,846 | 760 | 1.051 | 1.304 |
| Support | 56.93% | 1,831 | 758 | 1.233 | 1.480 |
| Accord | 56.78% | 1,862 | 783 | 3.079 | 4.137 |

The group mean gives each protein group the same weight. The counts give each case the same weight. All rows include failures. **First met the 52% target at 0.75 seconds or less.** No configuration met the 58% or 63% targets. Support gained 0.18 points over Jade across groups (paired 95% interval −0.77 to +1.32) and lost 15 hits overall. Accord gained 16 hits, but its group difference was just +0.03 points (−3.18 to +3.23).

The table uses one timed case per group. The timings cover process startup, loading the fold’s coefficients, reading inputs, preparing the molecules, searching, scoring, refining and writing the SDF. We used an AMD EPYC 9B45 with one numerical thread per command and ten commands in parallel. A second sample picked 160 cross-docks by a different hash ordering. The samples share two inputs. All 5,250 commands reproduced the expected SDF.

First runs a short search with 768 placement attempts. Reach makes 2,560 attempts. Jade combines both searches and retains up to 288 poses before selecting the best 48. Tide starts with First and skips Reach when the strongest distinct competitor has less than a third of the winner’s support. It skipped the long search in 1,711 cross-docks. First, Tide and Jade use the same 373 fitted energy coefficients and 306 force coefficients.

### How much does a shortlist cost?

We timed the [Fan command](fan.py) separately. Its one-pose setting is the timing control for the two longer lists. The command loads a different set of Python modules from the harness above. Compare rows within each table.

| Output | Mean seconds, one per group | Mean seconds, 160 cross-docks |
|---|---:|---:|
| Jade’s first choice | 0.877 | 0.896 |
| Up to nine highest individual scores | 0.900 | 0.934 |
| Fan, up to nine distinct starting orientations | 0.880 | 0.920 |

Fan added about 3 milliseconds on the group sample and 24 milliseconds on the 160-case sample. Search and scoring are shared across the returned poses. [Replay](replay.py) reproduced all 4,469 lists from the saved candidates, including the exact coordinates of Jade’s first pose. All 750 fresh commands wrote the expected SDF. [Timing and list lengths](evidence/fan.json)

### Explore all 21 settings

Generate an offline chart to compare mean and tail latency, change how cases are weighted and inspect paired gains and losses for each setting.

```sh
python3 -B -m research.quartz.explore quartz.html
```

[Timing data](evidence/timing.json) · [All first-pose results](evidence/folds.json) · [Methods](METHODS.md)

## What to work on next

Of Jade’s 1,675 misses, only 10 were within 2 Å and failed a physical check. We aligned the failed predictions to the training answers to distinguish errors in placement from errors in internal shape. We kept these alignments out of prediction.

| What it would take to get within 2 Å | Misses | Valid alternative in first five | Valid alternative in Fan | Potential gain over groups, points |
|---|---:|---:|---:|---:|
| Translation alone | 170 | 71 | 74 | 1.61 |
| Rotation and translation | 863 | 455 | 547 | 13.23 |
| A different internal conformation under the tested mappings | 632 | 204 | 254 | 6.36 |
| Already within 2 Å, physically invalid | 10 | 4 | 4 | 0.13 |

**The largest opportunity is choosing between orientations.** Fan contained a valid alternative for 547 rotation errors across 50 groups. The last column shows how much first-pose recovery could rise if we recognized every such alternative and made no new mistakes. Our pairwise selector Duel gained 41 cases and lost 33. Its group average fell by 0.16 points. The scoring terms we tried often favor the same incorrect orientation.

**Keystone** will test whether the strongest polar contacts survive small changes in nearby side-chain angles and hydrogen positions. The score will include the cost of rotating a side chain or disrupting a hydrogen bond within the protein. Compare with a rigid receptor on exactly the same shortlists, fitting extra terms only on the nested training side.

Start with five orientations. They cover 734 of the 879 misses that Fan can recover. Reaching 63% with two choices would require capturing 77% of their potential group-average gain after subtracting any new mistakes. Five choices bring that requirement down to 36%. Use all nine as the higher-budget comparison.

**Flexible ligands need a separate check.** With at least eight rotatable bonds, 219 of 370 misses needed a change of internal shape. Fan already contained a valid answer in 116 of those 219 cases. For the rest, test resampling flexible branches while holding a well-supported core in place. Measure whether this adds valid candidates before changing how they are ranked.

Our [accuracy target](PLAN.md) requires at least **63%** over groups and **1,972 valid first poses**. That requires a net gain of 126 hits over Jade and 6.24 points across groups. We also require improvement in at least four folds, a positive lower bound on the paired gain, at least 760 hits within 1 Å and at most two points lost on redocking. A candidate has to clear those checks before we consider a validation run.

All paired intervals resample whole protein groups 10,000 times. They describe variation across groups and omit uncertainty from trying multiple designs. The original Headwaters release test has already been used for Jade.
