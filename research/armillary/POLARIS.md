# A test of complementary search and scoring

The first comparison included three energies derived from a common six-search pool. Choosing perfectly among Truss and the first alternative from each refit could recover 2,260 of 3,521 cross-docks. That is 66.94% with each protein group weighted equally. Even perfect knowledge of when to switch cannot reach the [development threshold](PLAN.md) with that menu. Including all their shortlisted poses lifts that ceiling to 79.51%. The strongest empirical selector gains 12 cases across the whole panel and gives up more than a point in the group mean. This is a development observation after many comparisons.

## Combine lists from different engines

Compare the two-search Jade, the three-search surface score and the original six-search Truss candidates on exactly the same training records. Their sampling code and physical parameters overlap. They are separate proposals with correlated errors. Include the entire lists, and measure the price of retaining multiple copies of the same mode. Score one first pose per case. Only diagnostic ceilings may use the answer in making a selection.

As before, each pair of expert and fold must offer a prediction for a fitting case only when the fitted coefficients exclude both the fitting case's block and the outer assessment fold under the chemical purge. Require identical indexing across all sources or fail. Use the published first choices solely as controls and optional inference fallbacks. Never supply these single-exclusion choices to downstream fitting.

1. Apply all 20 physical checks to the geometrically eligible fitting poses. Compare to the previous clearance surrogate. Independently recount each outer choice with the verified physical flags.
2. Measure support from other searches at the level of placement, protein contacts, and chemical agreement. Distinguish disagreement over orientation from failure to reach the same region. Compare against decisions using only rank and score.
3. Fit a rule to distinguish a **rescue** from a **regression** when a second orientation looks promising. Compare direct switching with a common distribution over modes. Preserve the option to choose the original pose. Recount gains and losses separately.
4. Try a second source of evidence earlier in the search. Compare alternative training objectives on the same raw candidates. A distribution over all raw placements must allow many overlapping high-quality poses and a single shape that attracts most of the search. Evaluate support for a neighborhood separately from single-pose scores.

Keep the weight ceiling, outcomes and decision criteria fixed. Geometry-only screens may decide where to spend further compute on the training folds. A claim of better docking requires physical checks on the actual output. Every variation of the training exercise belongs in the record.
