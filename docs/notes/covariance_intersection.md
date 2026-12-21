# Covariance intersection

**Code:** `src/swarmtrack/swarm/fusion.py` (`ci_fuse`, `naive_fuse`).

## What it is
Two nodes hold estimates (a, A) and (b, B) of the same target. If their errors were independent, the optimal fusion would add the information:

$$ P^{-1} = A^{-1} + B^{-1},\qquad x = P\,(A^{-1}a + B^{-1}b) \quad\text{("naive")}. $$

In a swarm they are **not** independent. The two tracks may have been started from the same measurements, or one node may already have fused the other's track a step earlier. The cross-covariance is unknown, and adding the information counts the shared part twice: the fused P shrinks below the real error, and the filter becomes overconfident.

**Covariance intersection** (Julier and Uhlmann, 1997) uses a convex combination instead:

$$ P^{-1} = \omega A^{-1} + (1-\omega) B^{-1},\qquad x = P\,(\omega A^{-1}a + (1-\omega) B^{-1}b),\qquad \omega\in[0,1]. $$

For any cross-correlation, the result is consistent: P is at least the true error covariance. Geometrically, the fused ellipsoid encloses the intersection of the two input ellipsoids. ω is chosen to minimize det P (the default, matching the log-det information measure of [sensor_management.md](sensor_management.md)) or trace P, by a bounded scalar search plus a check of both edges.

## Evidence (unit tests)
- Two estimates with a shared error component, correlation ρ ∈ {0, 0.5, 0.9}, 1500 trials each. CI's mean NEES stays below the dimension (3): 1.53, 2.16, 2.66. Naive fusion gives 2.98 (exact, at ρ = 0), 4.27 and 5.30 (overconfident).
- The price of CI: at ρ = 0 it is conservative (NEES 1.53 instead of 3), meaning it throws away information that independent estimates would have given.

## Failure modes
- **Conservative.** With truly independent estimates, CI is worse than naive fusion. Fusion methods that track the common information (channel filters, split CI) recover some of it, at the cost of bookkeeping.
- **It cannot fix a wrong association.** Fusing two different targets gives a consistent-looking but meaningless estimate; association (t2ta) has to be right first.
