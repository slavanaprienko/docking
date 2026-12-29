# Gemini · test whether more independent searches can improve the ensemble

The first Aphelion comparisons gave 2,204 to 2,218 valid first poses out of 3,521. Perfectly choosing among the three leading versions would bring the group mean barely above our development criterion. The goal here is to supply new evidence for the same decisions while keeping the parameter cap. No new energy, training data or fitted weight may enter.

## Separate extra searches from new conformers

* **Original.** Reconstruct the released six-search pool from the receptor, query conformer and box. Check search counts, the two highest-scoring lists and the Truss result against the archived run before comparing any new searches.
* **Repeat.** Keep the same starting shapes and change the six independent search seeds. Hold the budget per search fixed. This estimates how much the outcome can change under sampling alone.
* **Complement.** Use those same new seeds but select additional low-energy conformers generated from the isolated query. Reward differences in distances between atoms in the same rigid part, then overall shape differences after accounting for symmetry. The protein and the positions of other molecules cannot participate in choosing starting shapes. Use only conformers that retain stereochemistry. If none are available, reuse the original shape. Record fallback counts.

Each run uses one CPU thread per molecule, with no change to the original five training folds or chemical purges. Repeated searches must use the same models trained outside their fold. Report the actual cost of each block separately. When blocks share exactly the same search, verify equality and count the shared work only once in an implementation.

## Combine at two stages

All six roles occur in each pool. Test each pool alone, pairs with the original and the union of all three. Initially select the top 48 under each of the two empirical scores from the combined set. Preserve raw score moments and stable order. A placement outside the first 48 in its own list cannot be among the first 48 of a union. Keep the exact coordinates, features and search origins of every retained placement to verify this reduction.

Compare fusion before orientation selection with independent orientation proposals combined afterward. Use the same [Cassini](CASSINI.md) and [Aphelion](ALMAGEST.md) controls and the combined [Rhea](RHEA.md) decisions. Preserve the score and coordinate controls from the original pool. Report the full geometric comparison, including first poses within 1 Å. For each active scoring family, run physical checks on the case and group leaders improving the matched original on both geometric measurements. Also check any additional candidate meeting all numerical development minima on geometry. Keep only measured, physically valid outcomes for a release decision. Eligibility remains [unchanged](RELEASE.md).
