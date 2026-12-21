# Decentralized tracking: local trackers, communication, track fusion

**Code:** `src/swarmtrack/swarm/comm.py`, `src/swarmtrack/swarm/fusion.py`; runner: `Config.decentralized = DecentralizedConfig(...)` (off by default).

## What it is
Each platform (a drone or a ground station) is a **node** that runs its own tracker on its own sensors only. Every step, nodes that can talk exchange their tracks and fuse what they receive. There is no central computer: each node keeps its own picture of the world. Centralized tracking is the special case of a single node owning every sensor, and that is literally how the runner implements it.

## Communication graph
Two nodes are linked at a step if they are within `comm_range` and the link survives an independent Bernoulli `dropout` (stream `comm`, one draw per pair and step). Messages go to **direct neighbours only**, with no relaying.

## What is exchanged, and when
Every step, each node sends a snapshot of its confirmed tracks (x, P). The alternatives were raw measurements (near-centralized, but bandwidth grows with the number of measurements) and information contributions with consensus (exact only on tree-shaped networks). Track exchange was chosen because it is the standard design and stays consistent under unknown correlation when fused with [covariance intersection](covariance_intersection.md).

## Receiving
1. **Track-to-track association:** the receiver computes $d^2 = (x_a - x_b)^\top (P_a + P_b)^{-1} (x_a - x_b)$ between received tracks and all of its own tracks, gated at χ²₀.₉₉(6) and solved by Hungarian. The cross-covariance is unknown and ignored.
2. **Associated:** the fused estimate (CI by default) is written back into the local filter, so later local updates start from it.
3. **Unassociated:** the track is **imported** as a new confirmed local track. This is how a drone that carries only a steerable beam gets anything to point at: on its own it never sees anything.
4. **Global IDs:** a union-find over (node, local ID) links associated tracks, so the same target carries the same global ID on every node.

## Two rules that keep it stable
- **Share only what you have seen yourself.** A node sends only tracks that its own sensors hit within the last `share_window` (3) steps; imported tracks are never forwarded. Without this rule, two nodes kept a dead target's track alive: each deleted its copy after five misses and immediately re-imported the other's, so the track coasted forever with growing uncertainty (1.03 false tracks per step in one run). This "echo" or rumour problem is generic to decentralized fusion.
- **Imported tracks expire.** A node's sensors may never see an imported track, and misses only count inside the field of view. An imported track with neither a local hit nor a fusion for `max_stale` (10) steps is dropped.

## Scoring
Each node is scored on its own picture, and the reported metrics are the **mean over nodes**. A blind node therefore pulls the mean down: that is the real cost of not centralizing.

## Result: what decentralization costs
`uv run python examples/compare_decentralized.py 200 17 18` (`docs/results/decentral_*`). 200 paired runs per scenario; Bonferroni over 2 scenarios × 7 pairs × 11 metrics. Means ± 95% CI; each decentralized value is the mean over nodes.

**Two static radar nodes** 8 km apart, each seeing everything (seed 17):

| tracker | OSPA [m] | RMSE\* [m] | NEES (6-D) | false tracks / step | trace(P_pos) [m²] |
|---|---|---|---|---|---|
| centralized | 17.40 ± 0.36 | 18.62 ± 0.22 | 6.25 | 0.057 | 342 |
| decentralized, no fusion | 26.01 ± 0.47 | 25.47 ± 0.26 | 6.10 | 0.113 | 681 |
| decentralized, CI, dropout 0 | 23.61 ± 0.44 | 21.89 ± 0.26 | 6.05 | 0.121 | 520 |
| CI, dropout 0.2 | 23.87 ± 0.44 | 22.19 ± 0.27 | 6.06 | 0.120 | 532 |
| CI, dropout 0.5 | 24.28 ± 0.44 | 22.79 ± 0.27 | 6.05 | 0.119 | 558 |
| naive fusion, dropout 0 | 44.90 ± 1.2 | 45.66 ± 0.51 | **553** | 0.552 | 283 |

- Decentralized with CI costs **+6.21 ± 0.25 m OSPA** against centralized (paired), but recovers about a third of the loss of not fusing (CI − none: −2.41 ± 0.24 m).
- CI stays **consistent** (NEES 6.05; 6 is ideal). Naive fusion is wildly overconfident (NEES 553): the double counting this note warns about, in the loop. Its tiny covariance makes the gates reject the targets' own measurements, so tracking breaks down.
- Dropout degrades gracefully: 20% costs +0.26 ± 0.14 m OSPA, 50% costs +0.67 ± 0.21 m.

**Drones** (`configs/drones.toml`: a surveillance radar node and two drone nodes with one beam each; seed 18):

| tracker | OSPA [m] | RMSE\* [m] | false tracks / step | continuity |
|---|---|---|---|---|
| centralized | 31.67 ± 0.49 | 9.50 ± 0.18 | 0.226 | 0.776 |
| decentralized, no fusion | 81.00 ± 0.87 | 49.45 | 0.355 | 0.213 |
| decentralized, CI, dropout 0 | 46.74 ± 0.64 | 14.23 ± 0.30 | 0.574 | 0.670 |
| CI, dropout 0.5 | 48.14 ± 0.64 | 15.85 ± 0.30 | 0.571 | 0.653 |

- Without fusion the drone nodes are blind: their beams can only aim at their own tracks, and they have none. CI fusion hands tracks over (OSPA −34.3 ± 1.0 m).
- The gap to centralized is much larger here: **+15.1 ± 0.4 m OSPA** and **+0.35 false tracks per step**. A diagnosis (3 runs on tuning seeds) found that the extra false tracks sit mostly on the *surveillance* node: clutter-born tracks 1–3 km from any target, with no hit for more than 10 steps, coasting until five missed surveillance scans (25 steps) delete them. The centralized tracker kills such tracks fast, because its beam policy aims at uncertain tracks, and a look that finds nothing counts as a miss. In the decentralized version a drone looks, misses and drops its copy, but **track exchange only carries positive information**: the surveillance node never hears about the miss. Sharing deletions or misses ("negative information") is the obvious next step.

\* RMSE counts only truth–track pairs matched within 100 m.

## Failure modes
- **Wrong associations propagate:** a node fuses two different targets, then shares the result.
- **CI is conservative,** so fused tracks are less precise than a centralized tracker would make them.
- **No negative information:** a neighbour's failed look at a track is not shared (see the drone result above).
- **Delays and stale information:** messages carry the state at the current step, and links are instantaneous here. Real links add latency, which would require out-of-sequence handling.
