# PoseX-CD Human 463 — Independent Pocket

How often does a docking engine recover the position of a new molecule when a structure shows where a different molecule binds? This study uses 463 human cross-docks from [PoseX](https://huggingface.co/datasets/CataAI/PoseX), covering 128 receptor structures and 38 PoseX groups.

The [Rosette CPU comparison](trim/README.md) uses the same case list and evaluator. It has separate case records and timings. The Trim control below is the original Linux run.

## Who gets to see what?

1. Select one site per receptor. Align the source receptor mmCIF to the supplied benchmark protein by matching alpha carbons. If the assembly fit fails, try matching individual chains. Accept a fit within 0.25 Å. Two structures needed chain fits.
2. Find organic nonpolymer components with at least six occupied heavy atoms and three carbons. Take the component with the most distinct protein heavy atoms within 5 Å, requiring at least eight. Retain only its heavy-atom positions and elements. The coordinates represent a potential binding site. Automatic selection may pick a cofactor or the wrong site.
3. Use that same site for every query against this receptor. No site component had the same component code as its query. Each engine receives the supplied cross-docking receptor and an independent starting conformer of the query. The experimental query coordinates stay outside pose generation and ranking.
4. Freeze the first output before evaluation. Score the pose exactly as returned. Never select another pose based on the result.

Every engine has the same source of pocket information, the separately bound molecule in the receptor structure. Trim uses its positions and elements directly. Conventional box-based workflows use the search bounds computed from the same positions. The evaluation compares complete docking workflows using the structural information available for that pocket. A controlled box-only experiment would measure search and scoring with the numerical pocket inputs held identical.

## How engines use the site

- **Trim** uses the midpoint of the site’s coordinate extrema along each axis. Each search width equals the larger of 20 Å and the corresponding span plus 8 Å. The CPU search generates candidates with a physics-inspired score. Trim uses pretrained LightGBM trees and a linear score over 890 interaction features to adjust the ranking. Five small neural networks guide rigid adjustments to shortlisted poses. This run used no library of historical ligands.
- **Mooring** uses the site centroid, up to 16 extra RDKit conformers, 1,024 search trajectories and 80 optimization steps. It retains up to 40 candidates. Three Contest networks score the candidates before local repair. Final ranking adds six times the centered site agreement score to the standardized network score. Half of the agreement score measures overlap in nearby protein contacts. The rest measures shape coverage in both directions. The site molecule is absent from the interaction energy.
- **Mooring + Lodestar** reranks the same candidate poses using a common chemical substructure of the query and the site molecule. We developed this variant after inspecting panel results. It changed 43 first choices. The other 420 kept the same first pose.
- **SurfDock** uses the site points to define the pocket and crop the surface. We ran both released [models](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/tree/6420335c79c7dc83157ffc2ea8e15f84f4bf5e5c) with 40 draws, 20 steps, a 3 Å scoring cutoff and ESM-2 layer 33 embeddings. The highest-confidence draw is the prediction.
- **AutoDock Vina 1.2.7**, **QuickVina 2.1**, **GNINA 1.3.3** and **smina 2020.12.10** use the same bounds as Trim, seed 17, exhaustiveness 8 and up to nine modes. The first mode is the prediction. Vina and QuickVina use shared Meeko PDBQT inputs. GNINA and smina use the receptor PDB and starting SDF. Meeko may discard unmatched residues. For receptors that failed standard preparation we used protein atom records and resolved alternate atom locations before conversion.
- **Uni-Dock 1.2.0** uses the same bounds and Meeko inputs with GPU detail mode and Vina scoring.
- **Uni-Dock 2** uses the same box with the balanced search preset, seed 17 and up to nine poses. The input receptor is converted to DMS and queries are grouped by receptor.
- **Vina-GPU 2.1** uses the Meeko inputs and the same box with 8,000 search lanes, heuristic search depth and seed 17.
- **AutoDock-GPU 1.6** uses AutoGrid 4.2.6 maps with 0.375 Å spacing. We round each box dimension up to an even number of grid intervals. The engine returns its lowest-energy pose from 20 genetic algorithm runs with heuristics and automatic stopping enabled, using seed 17.

GPU refers to the docking engine’s use of CUDA or OpenCL. GNINA combines CPU search and GPU neural scoring. CPU docking can run without a GPU.

## What counts as a hit?

One point requires symmetry-aware heavy-atom RMSD at most 2 Å after pocket alignment **and** all 20 physical checks on that same first pose. Missing files, rejected molecules and failed evaluations count as misses. Each case contributes one vote, even when several cases involve the same protein.

We used the [PoseX alignment procedure](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/complex_structure_alignment.py) and the [pinned evaluator](../results/external07/ALIGNED.md). Each engine can refine its own poses internally. These tables exclude any separate OpenMM relaxation after docking.

## How to read timing

All engines ran on the same Linux host with an NVIDIA H100 and a CPU quota of 22.1 cores. For each run, we divide elapsed wall time between the first and last saved successful output by the number of intervening output intervals. For Mooring and SurfDock, timestamps come from the candidate archives. The other workflows timestamp their selected poses. These batch measurements exclude initial setup, benchmark scoring and any later relaxation. They include interference from other jobs. Runs used different worker counts and search budgets, so timing ratios cannot establish a single-query speedup at equal resources. We did not measure the combined runtime of Mooring and Lodestar.

The [published PoseX scorer](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/calculate_benchmark_result.py) also reports group averages. Those percentages answer a different question. The [public SurfDock converter](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py) provides query crystal coordinates for surface preparation. The independent-site result is a local run under changed conditions. It does not reproduce or invalidate the published score.

## Ranking replay

The table records the original run. On a local replay of Lodestar using the same saved Mooring candidate poses, scores and ordering agreed on 458 of 463 cases. Five cases had no scaffold correction in the original log. A separate recheck applied corrections in those five cases and changed the first choice for one of them. The same result occurred with the original scoring function. The two-second RDKit scaffold search can return different results under different loads. We did not replace any original predictions with replay outputs.

## Limits

This is a development panel, reused throughout the project. We have not established training independence across every model. The score depends on receptor preparation, ligand chemistry, the site selector and sampling budget. It does not establish generalization to new protein families, affinity prediction or the ability to prioritize actives. For a prospective claim, freeze the engines and test on a separate, previously unused panel.

The early research names for Trim and Mooring were Precision and Keelson. Earlier reports used different case lists, reference-derived boxes, fixed-frame metrics or other validity checks. Do not pool those scores with this table.

## Verify the tables

From the checkout root, run `python3 benchmarks/independent/check.py` with NumPy installed. The script reads [outcomes.csv](outcomes.csv), checks that each engine has one record for every case, then prints hit counts and failure counts. Each record contains the case, receptor group, engine, backend, aligned RMSD in Å, 20 binary physical checks and any failure stage. A completed prediction outside the threshold scores zero without a failure label. A value of 1 means a physical check passed. Missing outputs have a failure label and blank measurements. The checker derives every hit directly from these fields. Repeating alignment and physical validation requires the original structures and poses.

Cases sharing a receptor group can have similar outcomes. For each comparison, we resample all 38 groups with replacement 20,000 times using seed 17, keeping all cases and both engines together within each sampled group. Each replicate computes the difference in hit rates over the resampled cases. We report the 2.5th and 97.5th percentiles in percentage points. These intervals describe individual comparisons on this panel. They do not adjust for testing multiple methods or repeated development on these cases.
