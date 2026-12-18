# Independent search with larger refinement budgets

With the pocket center shifted by 3 Å, the fitted thorough search recovered a near-native pose among the first nine in **85/90 runs**, up from **61/90** for the default. The fitted iterative search put one first in **61/90**, up from **37/90**. Both use only Fixed Dock for sampling, refinement and scoring.

## Redocking

Each cell gives rank-one / top-nine hits. The [geometric results](geometry.csv) use symmetry-aware heavy-atom RMSD below 2 Å in the receptor frame. The two previously studied human PoseBusters v2 panels contain 15 complexes each. Three seeds per complex give 90 correlated observations per condition. These exploratory comparisons reuse the same compounds for both center conditions.

| Search | Crystal center | 3 Å shift | Median seconds with shift |
| --- | ---: | ---: | ---: |
| Default | 46 / 71 | 37 / 61 | 0.044 |
| Thorough | 54 / 79 | 52 / 74 | 0.100 |
| Thorough with fitted weights | 59 / 85 | 58 / 85 | 0.194 |
| Iterative with fitted weights | 62 / 84 | 61 / 83 | 0.279 |

The shifted top-nine gains for fitted thorough search occurred on both panels, from 31 to 44 and from 30 to 41 out of 45 each. Across all 90 shifted runs the fitted thorough pool had a correct pose in the first 36 on 86 occasions. Better ordering of the surviving poses could still improve rank one.

For shifted centers, iterative search with fitted weights improved the number of rank-one hits on 17 complexes, worsened it on 2 and tied on 11. The gain was 26.7 percentage points, with a descriptive 95% bootstrap interval of 15.6 to 37.8 points. Fitted thorough search improved top-nine recovery on 12 complexes, worsened it on 1 and tied on 17. Its gain was also 26.7 points, with an interval of 13.3 to 41.1. [Paired analysis](paired.py) resamples 30 complexes with replacement 10,000 times using seed 303 and keeps each complex's seeds together. These intervals do not account for profile selection or shared protein families.

The timings cover four-thread process startup, map construction, search and output of up to 36 poses. Other jobs ran concurrently, so treat the timings as approximate. All 720 replayed default and preset runs matched the original rank-one and top-nine geometric indicators. Median paired slowdowns for the fitted thorough and iterative searches were 4.34× and 5.56× with the shift.

## Physical checks and protein-predicted sites

For seed 1, each geometric hit in the first nine was checked against the receptor with the archived PoseBusters redocking audit, including a separate single-thread internal energy check. An inconclusive check counts as a failure. The [audit table](physical.csv) records qualifying ranks and failed checks. The first two columns below use the same 30 complexes as above. The last column uses a separate retrospective panel of 24 human targets and the [protein-only site protocol](../predicted-sites/native-protocol.md).

| Search | Crystal center, 30 | 3 Å shift, 30 | Predicted sites, 24 |
| --- | ---: | ---: | ---: |
| Default redocking | 15 / 23 | 10 / 17 | — |
| Thorough | 18 / 27 | 19 / 24 | 5 / 7 |
| Thorough with fitted weights | 19 / 28 | 19 / 28 | 4 / 8 |
| Iterative with fitted weights | 20 / 28 | 22 / 28 | 4 / 7 |
| [Archived Vina multisite](../predicted-sites/vina.json) | — | — | 4 / 9 |

Each predicted pocket received the full search budget, up to three 20 Å cubes per receptor. We pooled the first 36 modes per site by energy, breaking ties by site then mode, and removed direct heavy-atom duplicates within 1.5 Å. Vina used its own [preparation and exhaustiveness allocation](../predicted-sites/vina-protocol.md). The older [Fixed Dock multisite run](../predicted-sites/native.json) used 384 starts total and reached 5 / 7. Expanding the fitted thorough cubes to 26 Å (`wide`) gave 3 / 8. On 9IXT and 9ZU3 the fitted thorough search found a geometric hit, but the first such poses ranked 50th and 16th. On 9Z2A the retained pool had no hit. An exploratory fine-grid run (`tight`) used the thorough preset with 0.25 Å spacing and a copy of the two-range coefficients with the steric coefficient changed to 2.0. It recovered 3 / 9 on the predicted targets. It gained 9ZU3 over fitted thorough search, but it lost a rank-one hit. It matched the Vina top-nine count with different hits. On the 30 redocking cases at seed 1, the same fine-grid control reached 20 / 29 geometric hits at the crystal center and 18 / 28 after displacement. These results do not establish active enrichment.

## Reproduce the geometric comparison

After installation, run the following command from the project root. The first panel ships with the source. The [second panel instructions](../search-profiles/README.md#reproduce) describe how to add the other 15 complexes with `--second-data`.

```sh
build/.venv/bin/python benchmarks/search_profiles.py --modes 36 \
  --profiles base thorough thorough_fitted iterative_fitted > build/deep-search.csv
```

The runner checks input hashes, uses CCD ideal coordinates and applies the same displacement per entry and seed across profiles. Compare the first and top-nine indicators by panel, entry, seed, offset and profile. The physical audit and predicted-site inputs depend on external research archives.

- `--thorough` uses 120 diverse conformers, 128 orientations, 64 refinement steps, 768 primary placements, 256 relaxed box restarts and 128 local trials.
- `--iterative` replaces those 128 local trials with 1,536 trials divided among up to 24 distinct starting poses. Each walk tries torsion changes or rigid and branch moves, then minimizes the pose. Four acceptance temperatures allow occasional uphill transitions. All trials compete for the final list. Each walk owns its state and output slots, so worker scheduling does not select the winners.
- The fitted profiles load [CASF two-range coefficients](../../weights/casf-two-range.fdweights). The presets alone keep ordinary scoring.
- The seed-one `large` and `large_fitted` controls used 384 conformers, 256 orientations, 96 steps, 4,096 primary starts, 1,024 relaxed box restarts and 512 independent basin trials. The fitted control recovered 27/30 shifted top-nine hits versus 28/30 with the smaller fitted thorough preset.

Two experimental rankers trained on Fixed Dock poses from 47 CASF complexes did worse than fitted energy on the 30-complex evaluation. A listwise model used contact distances, polar burial and pose agreement. An extremely randomized tree classifier used the same features. On shifted thorough poses they placed a hit first in 54 and 46 runs respectively, versus 58 for fitted energy. Neither ranker is included in the presets.

## What prevents recovery?

The [box audit](site-coverage.json) divides the 24 predicted-site cases into four groups. Four targets could not reach the 2 Å threshold inside any of the top three boxes, even if each ligand atom moved independently. Eight more had no hit among the retained modes despite passing this necessary condition. Four had a hit below rank nine, and eight had a top-nine hit. Only 15 of the 24 had an experimental pose that fit entirely inside one of the boxes. Fitting exactly is a stricter condition than meeting the RMSD threshold.

Run the diagnostic from the repository root with the [archived evaluation inputs](site-inputs.json). These include experimental coordinates for measuring coverage. Keep them out of docking and ranking.

```sh
python3 benchmarks/site_coverage.py benchmarks/results/deep-search/site-inputs.json
```

The [additional-site experiment](additional-sites.json) searched 39 more pockets across 16 targets. The other eight had no more predicted sites. With up to six sites, the retained pool recovered 14 targets instead of 12. For 9GJS the best pose at site five had 0.80 Å RMSD but ranked 25th across sites. For 9HFC a pose at site four had 1.89 Å RMSD and ranked 141st overall. Energy ranking kept first and top-nine hits at 4 and 8.

The [strain experiment](strain-summary.json) estimated ligand strain with MMFF94s on 6,480 fitted thorough poses. We allowed 0.10 Å of free heavy-atom motion before applying a harmonic restraint of 100 kcal/mol/Å². After minimization we removed the restraints for energy evaluation. Each original score received a penalty of 0.2 times the energy above the best conformer in that run, capped at 5. Original coordinates determined recovery. Across 180 correlated runs, first hits fell from 117 to 113 and top-nine hits rose from 170 to 171. All poses could be scored. The presets retain native scoring.

See the [research plan](research-plan.md) for the rationale and validation design.

After seeing the 9GJS result, we tried preserving the top three distinct global poses, selecting one distinct representative for each remaining site in predicted order, then filling the list to nine by global energy. This [exploratory allocation](coverage-physical.json) moved the site-five pose for 9GJS from rank 25 to rank 6. Physically valid top-nine recovery increased from 8 to 9 of 24. No other target changed status. This is a retrospective test motivated by the target it recovered.
