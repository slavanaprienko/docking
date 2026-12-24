# PoseX-CD Human 463 · Engine runs

The [original PoseX study](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/posex.md) uses a site molecule already bound to the receptor to identify the search region. Each method receives an independent starting conformer of the query. Reference poses enter the evaluation only after the first prediction is fixed.

The [case records](outcomes.csv) here cover the historical Trim control, Mooring and Mooring with Lodestar. See [Trim 0.15](../leaderboard/RELEASE.md) for the newer CPU model. The [comparison with other GPU methods](../leaderboard/GPU.md) uses the same 463 cases. The separate [CPU replay](trim/README.md) has its own timings.

## How the methods used the pocket

- **Trim** uses the midpoint of the site’s coordinate extrema along each axis. Each search width equals the larger of 20 Å and the corresponding span plus 8 Å. The CPU search generates candidates with a physics-inspired score. Trim uses pretrained LightGBM trees and a linear score over 890 interaction features to adjust the ranking. Five small neural networks guide rigid adjustments to shortlisted poses. This run used no library of historical ligands.
- **Mooring** uses the site centroid, up to 16 extra RDKit conformers, 1,024 search trajectories and 80 optimization steps. It retains up to 40 candidates. Three Contest networks score the candidates before local repair. Final ranking adds six times the centered site agreement score to the standardized network score. Half of the agreement score measures overlap in nearby protein contacts. The rest measures shape coverage in both directions. The site molecule is absent from the interaction energy.
- **Mooring + Lodestar** reranks the same candidate poses using a common chemical substructure of the query and the site molecule. We developed this variant after inspecting panel results. It changed 43 first choices. The other 420 kept the same first pose.

Mooring timings measure the interval between successful outputs on a shared H100 host. Worker counts and budgets varied. The [timing protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/posex.md#how-to-read-timing) explains which comparisons these measurements support.

## Ranking replay

The table records the original run. On a local replay of Lodestar using the same saved Mooring candidate poses, scores and ordering agreed on 458 of 463 cases. Five cases had no scaffold correction in the original log. A separate recheck applied corrections in those five cases and changed the first choice for one of them. The same result occurred with the original scoring function. The two-second RDKit scaffold search can return different results under different loads. We did not replace any original predictions with replay outputs.

## Verify the engine results

Run `python benchmarks/independent/check.py` with NumPy installed to check the case IDs, group assignments, three engine results and 20 physical flags. This historical check uses 20,000 paired bootstrap samples of 38 groups and seed 17. The [release comparison generator](../leaderboard/README.md) reports its own interval settings.

These cases have been used for development. The figures measure known-pocket pose recovery. They do not measure screening enrichment or generalization to unseen protein families.
