# Swarm scaling: drones × targets × link quality (T15)

**Question.** How does decentralized tracking behave as the swarm grows, as the number
of targets grows, and as communication degrades, compared with one central tracker
that receives every measurement?

## Scenario
`experiments/scenarios.py::swarm(base, n_drones, n_targets, comm)`:

- a surveillance radar at the origin, scanning every 5 steps; it starts tracks;
- `n_drones` drones evenly spaced on a 6 km ring around the target area (its center is
  `birth_pos`, 5 km from the origin). Each carries one precise radar with one beam and
  flies with the information-driven controller (see [drones.md](drones.md));
- `comm = "central"`: one tracker with every sensor; otherwise one tracker per platform
  with covariance-intersection fusion (see [decentralized_fusion.md](decentralized_fusion.md))
  over links of three qualities:

| links | range | dropout |
|---|---|---|
| perfect | ∞ | 0 |
| medium | 10 km | 0.2 |
| poor | 6 km | 0.5 |

Grid: 2, 4, 8 drones × 3, 6, 12 targets × {central, perfect, medium, poor}: 36 cells,
100 runs each, all cells on the same seeds (common random numbers). Base config:
`Config(birth_spread=1000.0)`, everything else default.

Command: `uv run python examples/sweep_swarm.py 100 19` (32 minutes on 14 cores).
Data: `docs/results/swarm_sweep.csv` (every cell and metric, mean and 95% CI),
`swarm_sweep_diffs.csv` (paired decentralized − central per cell, with Bonferroni CIs over
108 comparisons) and `swarm_sweep.json` (command, seed, git revision, grid). Figure:
`docs/figures/swarm_sweep.png`.

![Swarm sweep](../figures/swarm_sweep.png)

## Results
Mean OSPA [m] (95% CI about ± 0.5 to 1.3 m):

| drones | targets | central | perfect | medium | poor |
|---|---|---|---|---|---|
| 2 | 3 | 24.85 | 37.79 | 53.44 | 54.29 |
| 2 | 12 | 40.26 | 53.55 | 70.09 | 70.82 |
| 4 | 6 | 29.09 | 43.99 | 44.67 | 64.71 |
| 8 | 3 | 23.31 | 33.78 | 34.76 | 38.41 |
| 8 | 12 | 32.07 | 48.55 | 49.06 | 55.04 |

(All 36 cells are in the CSV.)

1. **Decentralization always costs.** Even with perfect links, decentralized − central OSPA
   is +10.5 to +16.5 m in every cell, all significant after Bonferroni. Part of the reason
   is the one found in T14c: nodes do not share the misses that would delete false tracks,
   so decentralized nodes carry 1.9–2.8 times as many false tracks per step as the central
   tracker. Part is the scoring: each node's own picture is scored and the scores are
   averaged, and a drone node's picture is never better than what it hears.
2. **Link quality acts through connectivity, not dropout.** The big jumps (+15.7 to
   +20.7 m over perfect links) occur exactly where the initial communication graph splits. With 2 drones at
   10 km or 6 km range, the far drone is isolated; with 4 drones at 6 km, two drones are
   isolated. An isolated drone has no tracks, so its beam has nothing to aim at, and its
   node reports an empty picture. (This was first inferred from the geometry; it is now
   instrumented and confirmed for drones cut off for the whole run, see "Scoring views"
   below.) Where the graph stays connected, 20% dropout adds only
   about +0.5 to +1 m (perfect → medium with 4 or 8 drones). With 8 drones at 6 km, the
   ring stays connected through multi-hop relays and the poor links cost +4.6 to +6.5 m.
3. **More drones help, but less than expected.** Centrally, 8 drones instead of 2 lower OSPA
   by 1.5 m (3 targets) to 8.2 m (12 targets): extra beams matter most when targets
   outnumber beams. Decentralized with perfect links the gain is similar (−4.0 to −5.0 m),
   but the gap to central does not close.
4. **False tracks drop when links are poor**, which looks like a gain but is not: isolated
   nodes hold fewer tracks of any kind, so they also hold fewer false ones, while OSPA
   gets worse. Always read false tracks together with OSPA.
5. **Safety.** The minimum separation between drones stays above 2.7 km in every cell
   (the ring spacing dominates; the repulsion of [drones.md](drones.md) is never needed).

## Scoring views and isolation (review item 4)
The primary score stays the node average. `uv run python examples/scoring_views.py 100 32 9` (`docs/results/scoring_views*`; 6 targets, 100 paired runs, seed 32; `Config(diagnostics=True)`) adds the best node of each run and splits node-steps into connected (at least one neighbour) and isolated (none):

| drones | links | node average − central [m] | best node − central [m] | drones never connected / run | their tracks / step | isolated drone-steps holding a track |
|---|---|---|---|---|---|---|
| 2 | perfect | +15.07 ± 0.74 | +11.20 ± 0.59 | 0 | – | – |
| 2 | medium | +31.32 ± 0.64 | +14.41 ± 0.60 | 0.99 | 0.000 | 12% |
| 2 | poor | +32.20 ± 0.67 | +15.31 ± 0.66 | 1.00 | 0.000 | 25% |
| 4 | perfect | +15.27 ± 0.80 | +12.47 ± 0.72 | 0 | – | – |
| 4 | medium | +15.81 ± 0.75 | +12.85 ± 0.68 | 0 | – | 65% |
| 4 | poor | +35.61 ± 0.77 | +16.98 ± 0.68 | 2.00 | 0.000 | 25% |
| 8 | perfect | +13.24 ± 0.72 | +11.12 ± 0.67 | 0 | – | – |
| 8 | medium | +14.12 ± 0.72 | +11.74 ± 0.69 | 0 | – | 65% |
| 8 | poor | +18.85 ± 0.67 | +14.58 ± 0.65 | 0 | – | 72% |

- **Drones cut off for the whole run hold no tracks** (0.000 per step in every cell where they occur). This confirms the T15 explanation of the big jumps.
- **Drones isolated only at some steps (dropout) keep tracks.** Their beams keep hitting the tracks they already had, which refreshes them, so the per-step "isolated" count alone says little.
- **Even the best node is worse than central** by +11.1 to +17.0 m. The scoring convention explains part of the gap (2.1 to 18.6 m between average and best), but not all of it.

## Dropout only, infinite range (review item 5)
The T15 links mixed range and dropout. `uv run python examples/sweep_dropout.py 100 33 9` (`docs/results/dropout_sweep*`; infinite range, 100 paired runs, seed 33; dropout p − dropout 0; * = Bonferroni over 90 comparisons):

| drones × targets | OSPA at p = 0 [m] | p = 0.2 | p = 0.5 | p = 0.8 |
|---|---|---|---|---|
| 2 × 6 | 46.49 | +0.27 ± 0.18 | +1.52 ± 0.29\* | +5.47 ± 0.57\* |
| 2 × 12 | 53.71 | +0.12 ± 0.22 | +0.95 ± 0.29\* | +5.14 ± 0.52\* |
| 4 × 6 | 44.26 | +0.15 ± 0.24 | +1.05 ± 0.25\* | +3.78 ± 0.35\* |
| 4 × 12 | 50.83 | +0.21 ± 0.23 | +0.92 ± 0.27\* | +3.98 ± 0.37\* |
| 8 × 6 | 42.38 | +0.11 ± 0.32 | +0.71 ± 0.32\* | +2.96 ± 0.44\* |
| 8 × 12 | 48.37 | +0.28 ± 0.23 | +0.62 ± 0.27\* | +2.84 ± 0.30\* |

- **Dropout alone costs little.** At 20%, no cell is significant. At 50% the cost is +0.6 to +1.5 m. Even at 80%, where 17–64% of drone-steps have no neighbour, it stays below +5.5 m, against +15 to +20 m when range splits the graph (finding 2).
- The cost is almost all missed targets (+2.6 to +5.2 m at 80%), while the false part shrinks slightly. More drones mean more redundant links, so a lost message hurts less (80%: +5.1 to +5.5 m with 2 drones, +2.8 to +3.0 m with 8).

## Caveats
- The geometry is fixed (one ring radius, the surveillance radar off center). The
  connectivity result depends on it; a different layout moves the jumps to other cells.
- Each comparison is paired on the same seeds, but the grid itself is exploratory:
  "A beats B" claims use the Bonferroni CIs in `swarm_sweep_diffs.csv`.
- RMSE in the CSV counts only truth–track pairs within 100 m.
