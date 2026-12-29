# Syzygy · can local corrections improve global ranking?

The additional [Libration](LIBRATION.md) step recovered 39 more physically valid first poses at 1 Å on the five training folds, with 11 more at 2 Å. Do the same contact measurements tell us which orientation to prefer at the start, even if we leave Truss's local search alone?

## A test of the link between placement and displacement

Fit the original 609 terms on the same Reach stream. Concatenate the 1,944 continuous contact integrals already used to move each atom. Estimate one set of weights for these terms. Compare three hypotheses.

1. **Rank only.** Use the same regularization as the other added feature blocks, at 0.01 and 0.05. Ignore the derivatives.
2. **One extra score.** Constrain the new weights to a scalar multiple of the previously fitted motion potential. Refit the original terms at the same time. Compare measured perturbations, nearby proposals from the six searches and both together. The scalar is absorbed in the potential.
3. **Joint fit.** Let contact weights vary individually. Penalize the difference between their projected gradients and those of the rescaled motion model. Reconstruct the tangent normal equations on both sets of movements, including their original diagonal regularizer. For the combined potential `f` and regularized tangent Gram matrix `H`, use `λ (w − a f)ᵀ H (w − a f) / (fᵀ H f)`. Here `a` is the scalar from the previous fit. Compare a zero target, which encourages a smooth score, with a fitted target at the same strength. Use λ of 0.01, 0.1 and 1.0. Keep the new rank penalty at 0.01.

Every solver uses only the fitting side of the corresponding purged fold, including the standardizations. Test the original rank fit and the independent motion fit against the archived coefficients. The sensor for each new pose sees only the original receptor, query and box. Neither the movement model nor a second copy of the weights is needed to evaluate the combined potential. The full score, motion and selector cost 2,943 coefficients.

## Decision

Freeze top 48 placements and nine spatial choices on the same six searches. Require agreement with the original control choices. Use the [same rule](LIBRATION.md) for forwarding the strongest group and case results that both improve over the raw spatial vote. Apply the existing movement, compare the first and selected modes separately, and perform the physical checks before discussing valid recovery. No additional selector is trained here. These are [development comparisons](PLAN.md).
