# How long did the earlier workflows take?

We reran three methods on all 612 cross-docks from the original matched comparison. Both Fixed Dock workflows finished every case. Vina timed out on five, leaving 607 completed pairs for the timing comparison. All three ran on the same Apple M2 with four native threads.

| Fixed Dock workflow | Ratio of total Vina time to Fixed Dock time (95% interval) | Median paired ratio | Ratio including input preparation |
| --- | ---: | ---: | ---: |
| Native search with the 0.7 pose ranker | 39.13× (29.67–50.80) | 26.81× | 37.05× |
| Development build with the 0.8 atom score and rigid adjustment | 4.90× (3.75–6.25) | 3.50× | 5.45× |

The development build delivered 273 valid first poses and 414 valid shortlists, matching the original 0.8 counts. Vina recovered 159 first poses and 262 shortlists in these timed attempts, compared with 159 and 263 in the archived accuracy study. Failures count as misses. The main [0.9 accuracy comparison](../../precision09/README.md#comparison-with-other-engines) uses the archived Vina scores. The [0.9 timings](../../precision09/speed/README.md) cover the current precision workflow separately.

## Study design

`timing.csv.gz` contains the 612 public common-success cross-docks and one row per timed command. The three arms are Fixed Dock 0.7.0 (`fixed`), AutoDock Vina 1.2.7 (`vina`), and standalone experimental refinement (`refined`). Each received the same registered receptor, ligand, pocket, seed, and four native threads. The refinement command's measured duration includes its own startup, search, ranking, refinement, and output. The timings are from a single Apple M2 host with other work allowed in the background.

The primary wall ratio divides total Vina seconds by total Fixed Dock seconds among cases where both replays succeeded. The supplement also adds common preparation to every command and Vina-specific PDBQT preparation to Vina. The wall and CPU fields retain the durations of failed attempts. Accuracy endpoints credit only successful predictions. `geom`, `valid` and `joint26` distinguish strict fixed-frame `<2 Å` geometry, PB26 validity, and both on the same pose. `joint8` adds the short UFF energy check. `joint120` retains the short check and uses its 120-second fallback when unavailable. Each endpoint has first-pose and top-nine values. The archived outcomes preserve the same three methods' comparator values.

`repeats.csv.gz` contains the first 36 main cases run again with reversed command order. Its statuses, timings and mode counts describe repeat attempts. It includes exact ordered-pose agreement when both predictions succeeded and agreement of the prepared Vina input digests. Accuracy comes from the main pass alone. Repeat summaries give wall and CPU variability, including results by initial command position. The selected prefix is a within-host repeatability check.

The paired timing and accuracy intervals resample whole original dependency clusters 10,000 times with seed 6206. Equal-group accuracy estimates give each original reference-receptor group the same weight. The matched sensitivity subset excludes receptor overlap with the previous 115-case PoseBusters study. The release supports reanalysis of retrospective known-pocket docking on this host.

## Recompute the results

Use Python 3.11 or later and NumPy from this directory. The checker locates the original `external07` data in the checkout or accepts `--public DIRECTORY`.

```sh
python supplement.py check
python runtime.py timing.csv.gz
python supplement.py summarize
python -m unittest test_supplement.py
```

`receipt.json` records hashes for the result tables and analysis code, the three upstream timing and evaluation keys, the pinned software versions, and the reconciled accuracy counts. `supplement.py` checks the case roster, both command schedules, all public archived controls and endpoint consistency. It also reports timing with measured preparation, the matched overlap exclusion, reversed-repeat variability, and energy sensitivity contrasts for the same poses.
