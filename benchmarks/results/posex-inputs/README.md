# How much does each model know about the pocket?

Several models recover more first poses than Fixed Dock on the same 638 human PoseX cross-docks. The gap survives a check for repeated inputs. Its size depends on what each method receives and how the pose is scored.

We joined **archived results** by case ID. We did not run the external neural models. This table asks whether the first pose had heavy-atom RMSD **≤2 Å after local protein alignment**, before optional relaxation. The [PoseX scorer](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/complex_structure_alignment.py#L324-L386) aligns the local protein environments after prediction and keeps the best match across eligible ligand copies. Physical validity and time are separate questions. The [fixed-frame experiment](../external07/README.md) uses a strict threshold and checks the same pose for physical validity.

| First pose, before relaxation | Hits in 638 | By case | Each of 43 receptor groups equally | Each of 228 sequence and SMILES pairs equally |
| --- | ---: | ---: | ---: | ---: |
| SurfDock | 487 | 76.3% | 76.4% | 75.9% |
| AlphaFold 3 | 440 | 69.0% | 71.4% | 72.8% |
| Chai-1 | 437 | 68.5% | 72.0% | 70.3% |
| Uni-Mol Docking v2 | 429 | 67.2% | 72.9% | 69.0% |
| Boltz-1 | 406 | 63.6% | 69.0% | 68.3% |
| GNINA | 298 | 46.7% | 52.6% | 47.9% |
| Fixed Dock 0.7 with earlier ligands and contact guidance | 279 | 43.7% | 52.3% | 46.4% |

This is the earlier guided search in the [original aligned table](../external07/ALIGNED.md). Each receptor group can include several ligands and each query can appear against several receptors. Equal input weights are a sensitivity check. Two rows sharing a sequence and SMILES can still present different structures to docking programs.

## Does repetition explain AlphaFold 3's result?

No. The public [input converter](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py#L14-L49) gives AlphaFold 3 protein sequences and a ligand SMILES, with one seed. It predicts a protein–ligand complex and can change the receptor. The [output adapter](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/extract_model_output.py#L79-L102) reads the selected structure. We could not verify the exact historical database contents, template hits or container image. See [PoseX Appendix B](https://arxiv.org/html/2505.01700v3#A2).

The 638 cases contain 167 distinct SMILES strings and 228 distinct combinations of ordered protein sequences and SMILES. AlphaFold 3 had the same binary outcome on every repeat within each combination. That does not establish that the coordinates were identical. With one vote per combination its recovery was 72.8%, versus 46.4% for the guided Fixed Dock run.

At case level, AlphaFold 3 gained 224 hits and lost 63 against the guided run, a difference of **25.2 percentage points** (95% interval 9.6 to 40.1). The equal-receptor-group difference was 19.1 points (5.2 to 32.9). GNINA's case-weighted difference was 3.0 points (−6.8 to 12.1). The paired bootstrap resamples 42 dependency clusters, keeping related cases together.

## What counts as a known pocket?

Several programs use the experimental ligand to locate the site. The key distinction is how much of its **shape** survives preprocessing. A box can reveal its center and size. An irregular crop can also reveal where individual parts of the ligand point.

| Protocol | How the public path defines the site |
| --- | --- |
| [Fixed Dock and local Vina](../external07/README.md) | Both get the midpoint of the experimental heavy-atom extents and the same box, with 8 Å added to each full width and a 20 Å minimum. The starting ligand geometry is shared. |
| [GNINA](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/run_gnina/run_gnina_help.sh#L8-L17) | The experimental ligand sets the search box through `--autobox_ligand`. A separate generated conformer is the docking input. |
| [Uni-Mol Docking v2](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py#L290-L328) | The experimental centroid and per-axis extents plus 10 Å define the grid. The ligand start is separate. |
| [Interformer](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/run_interformer/run_interformer.py#L43-L63) | The wrapper prepares a new conformer and uses the experimental ligand for [pocket extraction](https://github.com/tencent-ailab/Interformer/blob/8cced9b8a5d8c887787a8c8731d9f087563d4c7e/tools/extract_pocket_by_ligand.py#L62-L94). |
| [SurfDock](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py#L397-L410) | The experimental ligand determines which residues and surface regions to retain. |
| [AlphaFold 3](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py#L15-L49) | The converter supplies sequences and SMILES. The model constructs the complex and can move the protein. |

The archived results also mix approaches to receptor flexibility, ranking and computation. In the [PoseX paper's full cross-dock panel](https://arxiv.org/html/2505.01700v3#A5), SurfDock's reported geometric recovery changed from 76.00% to 77.04% after relaxation. Requiring physical validity as well changed the corresponding result from 37.06% to 74.36%. Those are paper-level aggregates under its validation protocol. They do not describe the 638-row human subset or our 26-check test.

A matched comparison for a new molecule would define the pocket once from an earlier receptor or a site annotation, use it for every query at that site, hide the test coordinates from all preparation and selection steps, and report unrelaxed and relaxed results separately. It should count failures, distinguish fixed-receptor docking from co-folding and time the whole pipeline.

## What did SurfDock receive?

[SurfDock](https://www.nature.com/articles/s41592-024-02516-y) uses the protein surface during pose generation and a learned score for selection. The public scripts also show why the benchmark's pocket definition matters.

1. The [cross-pair builder](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/dataset/posex/data.py#L637-L671) saves the experimental query ligand. A [separate routine](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/dataset/posex/utils.py#L145-L165) generates a fresh starting conformer.
2. The [SurfDock converter](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py#L397-L410) copies the experimental ligand into its input directory. The [wrapper](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/run_surfdock/run_surfdock_help.sh#L40-L54) calls the surface-preparation program.
3. At the [documented threshold](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/2f0422f6ddcfdfefc3fa61ef12a1d6406a589bce/comp_surface/prepare_target/computeTargetMesh_test_samples.py#L242-L249), the [mesh code](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/2f0422f6ddcfdfefc3fa61ef12a1d6406a589bce/comp_surface/prepare_target/computeTargetMesh_test_samples.py#L43-L115) selects residues within 8 Å of any ligand atom and filters the mesh using a 3 Å vertex cutoff before remeshing. Both selections can depend on the unknown orientation. The [ligand loader](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/2f0422f6ddcfdfefc3fa61ef12a1d6406a589bce/datasets/process_mols.py#L425-L434) and [sampling code](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/2f0422f6ddcfdfefc3fa61ef12a1d6406a589bce/inference_accelerate.py#L288-L300) generate and randomize starting placements.

We rechecked [the newer mesh implementation](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/6420335c79c7dc83157ffc2ea8e15f84f4bf5e5c/comp_surface/prepare_target/computeTargetMesh_test_samples.py#L55-L105) and its [8 Å call site](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/6420335c79c7dc83157ffc2ea8e15f84f4bf5e5c/comp_surface/prepare_target/computeTargetMesh_test_samples.py#L255). The crop still depends on the ligand. The [inference script](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/6420335c79c7dc83157ffc2ea8e15f84f4bf5e5c/inference_accelerate.py#L347-L358) ranks samples by learned confidence before loading the reference for evaluation. The [training and validation lists](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/tree/6420335c79c7dc83157ffc2ea8e15f84f4bf5e5c/data/splits) were unchanged between the two revisions.

The ligand-shaped crop is a more informative input than a pocket center. Fixed Dock also had location information derived from the reference, including the bounding-box center and padded extents. We have no historical execution logs establishing the precise settings used for every published prediction. A controlled comparison would rerun the models with identical receptor inputs and a pocket definition fixed independently of the test ligand.

We found **no exact PDB entry overlap** between the 371 entries in all 1,312 PoseX cross cases and the public [SurfDock training and validation lists](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/tree/2f0422f6ddcfdfefc3fa61ef12a1d6406a589bce/data/splits) of 16,379 and 968 IDs. This check cannot establish absence of related structures, ligands or pretraining exposure. In a [SIFTS mapping](https://www.ebi.ac.uk/pdbe/docs/sifts/), at least one training chain matched a target accession in 508 of the 638 human cases. We could map 16,107 of the 16,379 training entries. SurfDock recovered 114 of 130 cases without an observed match, but two groups account for 112 of those 130. A shared accession alone says nothing about the precise pocket or interaction.

## An answer-informed diagnostic

**These numbers cannot be used as docking results.** On the already assessed cross-docks, we asked how much information the *experimental* ligand's crop contains. The diagnostic never enters a prediction or a fitted model. We did not run SurfDock or estimate a corrected SurfDock score.

We held the candidates fixed and picked the pose whose set of nearby residues had the largest Jaccard overlap with the experimental set. For the surface sensitivity we sampled 48 points per receptor heavy atom near the box and kept sites exposed to a 1.4 Å probe. A mask retained sites within 3 Å of a ligand atom. This point approximation differs from SurfDock's triangulated surface. The combined rule averages residue and surface overlap. The box control minimizes the summed squared errors of its six faces. Ties follow the original order.

| Information used to select one pose | Among 24 original ranked candidates | Among all saved candidates |
| --- | ---: | ---: |
| Original order in that set | 227 | 103 |
| Closest box center | 201 | 114 |
| Closest full box | 208 | 132 |
| Closest experimental heavy-atom centroid | 206 | 138 |
| Exact set of residues within 8 Å of the experimental ligand | 277 | 280 |
| Same residue rule after random rotation, average | 92.5 | 31.2 |
| Approximate surface mask | 318 | 372 |
| Both masks | 342 | 386 |
| Any geometry hit in the set | 455 | 526 |

Each cell counts cases with symmetry-aware RMSD **<2 Å in the supplied frame**. The denominator is 638, including 14 failures. We checked the residue sets against Bio.PDB on every prepared case. For the rotation control we preserved conformation and centroid, drew 12 rigid rotations per case and averaged their outcomes within each case before resampling clusters. An arbitrary rotated ligand can clash with the protein, so the rotation control measures sensitivity to orientation.

Among the 24 candidates, knowing the exact residue set raised recovery over the closest full box by **10.8 points** (95% interval 5.8 to 15.9). Both masks together raised it by 21.0 points (15.5 to 27.2). These differences establish that the input can carry pose information. How much a particular model uses it remains open.

## Verify the counts

Run from this directory with Python 3.12 and NumPy. The scripts validate the evidence files before recomputing the tables and paired intervals.

```sh
python comparison.py
python crop_summary.py
python -m unittest test_posex_input_review.py
```

[groups.csv](groups.csv) encodes exact input equality and the observed accession matches. Use `python comparison.py --benchmark PATH` with the original PoseX cross-docking benchmark CSV to verify the first two labels. [source.json](source.json) records hashes, mapping coverage and split counts. [crop.csv](crop.csv) contains binary outcomes and counts of successes in 12 rotations. [crop-source.json](crop-source.json) records the inventory and computation fingerprints. These files reproduce the statistics from outcomes. Recreating the molecular masks would require the original structures and internal candidate pools.

**Credit.** Published method outcomes were adapted from the [MolAS archive](https://doi.org/10.5281/zenodo.17760688) by Yiliang Yuan, Jiabao Brad Wang, Siyuan Cao, Hongxuan Wu and Mustafa MISIR ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We used the human subset and binary outcomes in [the existing evidence](../external07/ALIGNED.md), added input groups and recomputed the summaries. See the [MolAS article](https://link.springer.com/article/10.1186/s13321-026-01168-8) and [PoseX dataset](https://huggingface.co/datasets/CataAI/PoseX).
