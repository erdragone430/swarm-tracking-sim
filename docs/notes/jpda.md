# JPDA and the likelihood-ratio GNN cost

**Code:** `src/swarmtrack/association/jpda.py` (`gate_clusters`, `jpda_betas`, `pda_update`), `associate_with_miss` in `association/gnn.py`, `Tracker(association="jpda", gnn_cost="lr")`, `Config.association / jpda_cap / tracker_pd`. Experiment: `examples/compare_jpda.py`.

## What it is
GNN makes a **hard** decision: each track takes the one measurement that the assignment gives it. **JPDA** (joint probabilistic data association) keeps the uncertainty. It computes, for every track, the probability β_ij that measurement j is its own (and β_i0 that it was missed), and updates with a **weighted mixture** of all candidate measurements.

## Key equations
A *joint event* θ assigns each track at most one gated measurement and each measurement at most one track; everything unassigned is clutter. With detection probability P_d, gate probability P_G, clutter density λ (false alarms per unit measurement volume) and g_ij = N(y_ij; 0, S_i):
$$P(\theta) \propto \prod_{(i,j)\in\theta} \frac{P_d\, g_{ij}}{\lambda} \prod_{i \text{ missed}} (1 - P_d P_G),\qquad \beta_{ij} = \sum_{\theta \ni (i,j)} P(\theta)$$
Only tracks that share measurements interact. So the gate graph is split into **clusters** (connected components), and the events are **enumerated exactly** inside each cluster (`test_jpda_matches_bruteforce_small` checks this against enumeration over everything). If a cluster could have more than `jpda_cap` = 10 000 events (bound ∏(1 + gated_i)), it falls back to GNN, and the `jpda_fallback` metric reports how often that happened.

**PDA update** with the combined innovation $\bar y = \sum_j \beta_{ij} y_{ij}$:
$$x^+ = x + K\bar y,\qquad P^+ = \beta_0 P + (1-\beta_0)(P - KSK^\top) + K\Big(\sum_j \beta_j y_j y_j^\top - \bar y \bar y^\top\Big)K^\top$$
The last term is the *spread of the hypotheses*: when two measurements are both plausible, the covariance grows. With one measurement, β = 1 and no clutter, this is exactly the Kalman update (`test_jpda_single_meas_equals_kf`, EKF and UKF).

For track management, a track counts a hit if β_0 < 0.5. A measurement is free for initiation if Σ_i β_ij < 0.5.

**Likelihood-ratio GNN cost** (`gnn_cost="lr"`): the same terms, used for a hard assignment. Pairing (i, j) is worth it only if $P_d g_{ij} / \lambda > 1 - P_d P_G$, i.e. if it beats "track missed, measurement is clutter". The cost is $-\log$ of that ratio; Hungarian runs on a matrix padded with one zero-cost "missed" column per track, so bad pairs are left unmade.

## Intuition
JPDA is the right answer when a track's gate holds several plausible measurements: averaging is better than betting on one. Its known weakness is the flip side. Close targets share measurements, both tracks get pulled toward the middle (**coalescence**), and their covariances inflate.

## Measured
Data: `docs/results/jpda_*`, figures `docs/figures/jpda_clutter_*.png`. RMSE counts only pairs within 100 m.

**Clutter grid** (default scenario, 3 / 10 / 30 / 60 clutter points per scan, 200 paired runs, fresh seed 11, Bonferroni over 64 comparisons). **No difference at any clutter level.** JPDA − GNN OSPA ≈ −0.017 ± 0.022 m, and LR − GNN ≈ −0.022 ± 0.028 m, at every level. The radar is so precise, and the clutter spread over so large a volume (7.5 km × 2π × 1 rad), that a gate almost never holds a false alarm. In an instrumented check (10 runs at 60 clutter points), only 0.08% of the gate clusters held more than one measurement. With nothing to disambiguate, JPDA's β for the true detection is ≈ 1, and it *is* GNN. Clutter still costs something (OSPA 28.5 → 30.1 m from 3 to 60 points per scan, through more false tracks), but at initiation, not in association.

![OSPA difference vs. clutter](../figures/jpda_clutter_ospa.png)

**Crowded scenario** (8 targets, σ_r = 60 m, σ_ang = 20 mrad, 30 clutter points per scan; 1000 paired runs, fresh seed 12, Bonferroni over 48). Gates overlap here: 12% of the clusters held several measurements, 14% several tracks. The largest event bound was 144, so the cap never triggered (fallback rate 0). This scenario is hard for every method: OSPA ≈ 75 m, continuity ≈ 0.60.

| method | OSPA [m] | ID switches | false tracks/step | NEES |
|---|---|---|---|---|
| GNN, d² | 75.42 | 0.949 | 1.840 | 6.44 |
| GNN, LR cost | 75.38 | 0.880 | 1.830 | 6.46 |
| GNN, NLL cost | 75.39 | 0.883 | 1.831 | 6.46 |
| JPDA | 75.84 | **1.469** | 1.884 | 7.00 |

- **JPDA is worse than GNN:** OSPA +0.42 ± 0.11, ID switches +0.52 ± 0.10, continuity −0.009, NEES +0.57. This fits coalescence. When targets get close, shared measurements pull both tracks together and the tracks then swap. The two-point-initialized GNN is a strong baseline, and JPDA gives up its sharp decisions.
- **LR and NLL costs help GNN a little:** ID switches −0.069 ± 0.030 (LR) and −0.066 ± 0.029 (NLL), false tracks −0.011 / −0.009. Both add the ln|S| term; the LR cost also prices the miss/clutter alternative.
- **Pd mismatch** (tracker assumes P_d = 0.45 or 0.99; truth 0.9). Assuming 0.45 slightly *improves* OSPA (JPDA −0.22 ± 0.08, LR-GNN −0.30 ± 0.05), entirely through fewer false tracks (−0.04/step). A lower P_d makes "missed" more plausible, so weak pairings are declined more often. ID switches don't change significantly. Assuming 0.99 gives −0.11 ± 0.04 for JPDA. Both directions are mild; JPDA is not fragile to P_d here.

## Failure modes
- **Coalescence** of close tracks (above). Remedies in the literature are JPDA* (prune events that swap identities) or set-JPDA.
- **Cost.** The exact enumeration is exponential in cluster size. Clusters stayed small here; T08 may compare loopy belief propagation if they grow.
- **Hard decisions remain** for track management (β_0 < 0.5) and initiation (Σβ < 0.5), as simple thresholds.
- **IMM + JPDA is not supported** (the IMM has no single gain); it raises.
