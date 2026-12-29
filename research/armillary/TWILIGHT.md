# Twilight · compare two orientation lists under the same budget

Halley's agreement decision and Cassini's second placement score each recover about 2,200 training cross-docks. Yet in 182 cases only Halley finds a valid first pose and in 180 only Cassini does. Choosing correctly with hindsight would recover 2,386 of 3,521 and average 70.45% across groups. That is a diagnostic ceiling for those two decisions. Deploying both unchanged would exceed the coefficient limit.

## Give one selector both lists

Use the same six searches twice. In the first path, rank placements with the original energy, identify orientations and apply the original corrections. In the second path, move the strongest placements with the new contact potential and reassess them using the complementary energy before identifying orientations. Both paths share their fitted coefficients. The two placement scores and correction fields together cost 3,469 values. The frozen 84-value fallback brings the total to 3,553. This leaves up to 543 values to compare proposals.

Recompute the complementary score with five single exclusions and ten double exclusions. Confirm the single exclusions reproduce the existing coefficients. For a training observation from B used to learn the decision for A, every upstream fit must use the intersection of the permitted training rows for A and B. Neither a fitted decision nor an outcome from A can become a feature. Use only the original searches, receptor, query and box at inference. Store the corrected locations and descriptors before measuring the distance to the experimental pose.

## Test whether agreement is informative

Begin with simple agreement and separate mixture controls. Then fit a single shared linear function to score candidates from both lists. Use the same geometric, ring and stability measurements as the successful single-list selectors. Describe the other list's support at the same spatial location, including its contact pattern, proximity and displacement. Compare absolute score differences across lists with scores normalized within each list. Limit the effect of duplicated near-identical poses. Test both selecting a position and projecting a small consensus displacement into the ligand's permitted degrees of freedom.

For training, use symmetry-corrected distances and smooth targets near 2 Å. Earlier fitting paths already tested the contribution of individual physical validity labels. Here the geometric fitting signal applies uniformly to both lists. At evaluation all models still need the same 20 checks on their own first pose. Compare the unshifted list, the shifted list and the union. Retain all geometric rows. Advance both count and group leaders exceeding the matched control on both measures, plus any model for which geometry permits qualification. Use the [same release criteria](RELEASE.md). If none qualify, the validation data stay closed.
