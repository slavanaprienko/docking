# Fixed Dock 0.5 benchmark report

A wider search recovered more candidate poses. Picking the first pose and ranking active compounds remain harder. These retrospective panels overlap. Adding up hits across tables would count some proteins several times.

The development executable still printed 0.4.0 during the experiments. The records preserve its hash and version. The published 0.4.0 binary lacks the new presets. Use 0.5.0 to run them. “Fitted” means adding [CASF weights](../../weights/casf-two-range.fdweights). No external model ranks Fixed Dock poses here.

## Paired human proteins

Each cell gives **first / top-nine** geometric hits. A hit requires symmetry-aware heavy-atom RMSD below 2 Å in the receptor frame. Physical validity is a [separate test](../deep-search/README.md). The last two columns evaluate the same 21 proteins twice. A missing site for 8AWI counts as a miss for both methods.

| Search | Supplied site, 59 | Ligand removed, 38 | Unbound, supplied site, 21 | Unbound, predicted site, 21 |
| --- | ---: | ---: | ---: | ---: |
| Default | 17 / 36 | 16 / 29 | 1 / 7 | 2 / 4 |
| Thorough | 26 / 42 | 24 / 33 | 2 / 9 | 1 / 5 |
| Thorough fitted | 25 / 40 | 22 / 33 | 3 / 7 | 2 / 5 |
| Iterative | 22 / 41 | 20 / 33 | 2 / 8 | 1 / 5 |
| Iterative fitted | 27 / 39 | 24 / 33 | 3 / 6 | 1 / 5 |
| Vina 1.2.7 | 27 / 38 | 24 / 33 | 3 / 5 | 3 / 6 |

All four net top-nine gains for thorough search came from unbound receptors with supplied sites. Across 59 proteins, nine hits were unique to thorough search and five to Vina. The paired difference was +6.8 percentage points (95% bootstrap interval −5.1 to +18.6, exact McNemar p = 0.424). These exploratory intervals omit profile selection and family dependence.

We compared fresh native runs with archived Vina runs at exhaustiveness 8, using ideal CCD inputs, seed 1, four threads and 20 Å boxes. Recompute the [paired statistics](paired-human.json) from the [bound](holo.json) and [unbound](apo.json) records with `python benchmarks/paired_human_pose.py` from the repository root.

## Other pose benchmarks

| Cohort | Default | Thorough fitted | Vina |
| --- | ---: | ---: | ---: |
| [Astex](astex.json), 60 paired | 28 / 47 | 30 / 45 | 32 / 46 |
| Astex, 42 human pairs within those 60 | 17 / 31 | 20 / 31 | 21 / 32 |
| [PoseBusters v2](posebusters-results.json), 115 human cases | 41 / 82 | 55 / 93 | — |
| [DockGen](dockgen-results.json), 9 paired | 1 / 7 | 4 / 7 | 4 / 6 |

These runs used reference centers. Astex included 63 eligible cases from 85. Fixed Dock completed 61 and Vina 60. Counting failures as misses gives 29 / 48, 31 / 46 and 32 / 46 respectively. The [PoseBusters roster](posebusters-roster.json) selected 115 human cases from [308 deposited cases](https://zenodo.org/records/8278563). All 115 completed with archive receptors and independent conformers. On a [separate 15-case comparison](posebusters-comparison.json) with deposited receptors and CCD inputs, fitted thorough search scored 8 / 15 and Vina 9 / 12. The [DockGen roster](dockgen-roster.json) selected 15 human cases from [189 test entries](https://zenodo.org/records/10656052). Fixed Dock completed 11 and Vina nine. Counting failures as misses gives the same hit counts over 15 attempts. The small paired sample limits interpretation.

[CASF-2016](https://pubmed.ncbi.nlm.nih.gov/30481020/) includes several distinct tasks. Of 54 human complexes here, 47 contributed to fitting. Only five cases from one protein had a fully unseen accession. On those five, default and fitted native-pose scores each had Spearman correlation 0.40 with measured affinity. [CASF summary](casf.json) · [Predictions](casf-predictions.json)

The [PoseBench archive](https://doi.org/10.5281/zenodo.19138652) also permits a [comparison among published predictions](posebench-conditional.json). For Vina with P2Rank, DiffDock and RoseTTAFold All-Atom respectively, first-run unrelaxed hits were 4, 35 and 11 on 50 shared Astex keys, 7, 40 and 34 on 122 PoseBusters keys, and 0, 3 and 6 on 11 DockGen keys. Missing RMSDs on shared keys count as misses. Conditioning on common outputs changes the population. These [PoseBench protocols](https://www.nature.com/articles/s42256-025-01160-1) differ from the reference-centered runs above.

## Virtual screening

[LIT-PCBA](https://pubmed.ncbi.nlm.nih.gov/32282202/) includes experimentally tested inactives. We evaluated four assay panels covering ESR1 agonism and antagonism, PPARG and TP53. Of 15,841 eligible entries, 15,837 scored. We kept failures at the bottom. Only **21 of 173 actives** reached the [793-compound shortlist](lit-pcba-shortlist.json). No ESR1 agonist active survived. Redocking only the shortlist cannot recover those missing compounds.

The [matched analysis](lit-pcba.json) covers 15,806 entries with concordant labels and published scores, including 173 actives. Hit counts sum across assays. Other columns average assays equally. EF1 measures enrichment over random selection in the top 1%, AP is average precision and AUROC measures discrimination across all thresholds.

| Ranking | Actives in 161 slots | EF1 | AP | AUROC |
| --- | ---: | ---: | ---: | ---: |
| Fixed Dock default | 2 | 0.76 | 0.0229 | 0.661 |
| Redock top 5% with fitted thorough search | 3 | 1.87 | 0.0229 | 0.662 |
| AutoDock-GPU | 3 | 1.80 | 0.0236 | 0.624 |
| AutoDock-GPU plus GNINA CNNaffinity | 8 | 6.57 | 0.0304 | 0.707 |

The [published comparator scores](https://doi.org/10.1208/s12248-026-01328-6) used the same receptor structure only for ESR1 antagonism. Compound matching leaves preparation differences in place.

On [five DUDE-Z panels](dudez.json), Fixed Dock found 38 actives in 186 slots versus 46 for [published DOCK 3.7 scores](https://pmc.ncbi.nlm.nih.gov/articles/PMC7913603/). Among 18,230 shared IDs with 304 actives, mean EF1 was 12.02 versus 13.25 and mean AUROC was 0.787 versus 0.754. Higher AUROC did not predict better shortlist yield. These decoys differ from measured inactives.

A [size correction](size-control-protocol.json) left LIT-PCBA at two hits and reduced DUDE-Z hits from 38 to 29. [Control results](size-control.json)

## Next experiment

On five human kinases in PKIS2, comparing how two compounds scored across two targets identified the correct selectivity direction in 60.4% of comparisons, averaged over ten target pairs. Single-target comparisons averaged 55.5%. Only six pairs improved. The 3,375 complete comparisons reuse compounds, so this pilot cannot establish a screening improvement. [Protocol](selectivity-protocol.json) · [Results](selectivity.json) · [Research plan](strategy.md)
