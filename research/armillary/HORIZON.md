# Horizon · when to score the ring contacts

Sundog changed 77 first-pose outcomes for its nine-place ring model with a conservative replacement rule. It improved the count by 19. Its group mean, however, depended heavily on one-case groups. If the contact potential misses a real orientation before the selector starts, refining the final decision has limited value.

## Change the energy earlier

Measure the same ring and carbonyl observations at **every unrefined placement** from the original six searches. Start with the same empirical target, search subset, normalization, protein weights, exclusions and regularization that produced Truss. Require reproduction of the original fit, 48 energy choices and first spatial vote.

Compare ring-only, distance-only, plane pairs, plane–atom contacts and the full table, with the original and a fivefold stronger penalty on the extra coefficients. Also remove all plane observations from the same fit as a numerical check. Keep the regularization of the original 609 terms unchanged. Use nested fits for any predictions used in a second training stage.

## Outcomes

Before refinement, measure the leading placement by score and by spatial vote, and whether at least one placement within 2 Å is among the first 3, 5, 9 modes or the first 48 energy choices. Retain every comparison. If any new vote improves over the control in both count and group average, take the best group average and the best count among those candidates for the same physical refinement and first-pose checks. Break ties by the other outcome, fewer fitted values and lexical order. This filter controls how much to spend on physical evaluation. Only joint success on the actual written first pose counts toward the [development target](PLAN.md).
