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
- The gap to centralized is much larger here: **+15.1 ± 0.4 m OSPA** and **+0.35 false tracks per step**. A diagnosis (3 runs on tuning seeds) found that the extra false tracks sit mostly on the *surveillance* node: clutter-born tracks 1–3 km from any target, with no hit for more than 10 steps, coasting until five missed surveillance scans (25 steps) delete them. The centralized tracker kills such tracks fast, because its beam policy aims at uncertain tracks, and a look that finds nothing counts as a miss. In the decentralized version a drone looks, misses and drops its copy, but **track exchange only carries positive information**: the surveillance node never hears about the miss. This explains only about half of the gap; see the decomposition below.

### Where the drone gap comes from: OSPA decomposition
With p = 1, OSPA is the sum of four parts, each divided by max(|truth|, |tracks|): **localization** (assigned pairs closer than c = 100 m), **cut-off** (assigned pairs at or beyond c: a wrong track, i.e. a miss and a false track at once), **missed** (targets left without a track) and **false** (tracks left without a target). `Config(diagnostics=True)` adds these parts to the metrics, plus per-node values (`ospa_miss@uav0` etc.).

`uv run python examples/ospa_breakdown.py 200 30 9` (`docs/results/ospa_breakdown*`; 200 paired runs, seed 30, decentralized CI at dropout 0 minus centralized; every row below is Bonferroni-significant over the 36-row table):

| part [m] | centralized | node average | surveillance node | drone nodes |
|---|---|---|---|---|
| OSPA | 32.19 | +15.07 ± 0.49 | +21.66 ± 0.81 | +11.77 ± 0.42 |
| localization | 4.85 | +0.39 ± 0.08 | −0.14 ± 0.07 | +0.66 ± 0.09 |
| cut-off | 0.71 | +1.19 ± 0.20 | +2.07 ± 0.35 | +0.75 ± 0.14 |
| missed | 19.21 | +6.45 ± 0.38 | +5.44 ± 0.46 | +6.96 ± 0.38 |
| false | 7.42 | +7.04 ± 0.40 | +14.29 ± 0.81 | +3.41 ± 0.28 |

- **False tracks explain less than half of the gap (+7.0 of +15.1 m).** On the surveillance node the false part is the same with CI fusion as with no fusion at all (+14.29 ± 0.81 vs. +14.30 ± 0.81): fusion never removes a clutter track, which fits the missing negative information above.
- **Missed targets explain the other half (+6.5 m), and they have a different cause: slower confirmation.** On tuning seeds (20 runs, seed 1000), a target that one node misses is missed by every node, so it is not a sharing failure, and once a target has been tracked it is never lost (centralized or not). All the missed target-steps come before a target's first track: 20.7% of target-steps centralized, 31.7% decentralized. The centralized beam policy also aims at *tentative* tracks, so the precise drone beams confirm a new target within a few steps. Nodes only share *confirmed* tracks, so in the decentralized version the surveillance radar (one scan every 5 steps, 3 hits to confirm) must confirm every target alone. On seed 30, the confirmation delay is **+4.4 ± 0.2 s** and continuity **−0.107 ± 0.005**.
- Sharing misses addresses the false part only; the missed part needs unconfirmed tracks shared with the drones. Both now exist as opt-in flags, and together they close the gap: see [shared_evidence.md](shared_evidence.md).

\* RMSE counts only truth–track pairs matched within 100 m.

### Share window in steps or in scans (review item 2)
`DecentralizedConfig(window_unit="scans")` (opt-in) counts `share_window` and `max_stale` in the node's own scan periods instead of steps, so the surveillance radar (one scan every 5 steps) shares tracks hit in its last 3 scans (15 steps) instead of its last 3 steps. `uv run python examples/compare_window_unit.py 200 31 9` (`docs/results/window_unit_*`; 200 paired runs, seed 31, scans − steps):

| dropout | OSPA [m] | false part [m] | missed part [m] | false tracks / step |
|---|---|---|---|---|
| 0 | +7.48 ± 0.44 | +5.36 ± 0.37 | −0.52 ± 0.12 | +0.270 ± 0.012 |
| 0.5 | +6.00 ± 0.38 | +4.74 ± 0.35 | −0.51 ± 0.12 | +0.227 ± 0.013 |

**The per-scan rule is worse,** and the step rule stays the default. A longer window lets the radar keep sharing clutter-born tracks that were hit once, and the drones import them. The 3-out-of-5 gaps of the step rule cost little: closing them recovers only 0.5 m of missed targets, probably because imported copies survive `max_stale` = 10 steps across a gap (not measured separately).

## Failure modes
- **Wrong associations propagate:** a node fuses two different targets, then shares the result.
- **CI is conservative,** so fused tracks are less precise than a centralized tracker would make them.
- **No negative information by default:** a neighbour's failed look at a track is not shared (see the drone result above) unless `share_looks` is on.
- **Only confirmed tracks are shared by default:** a neighbour cannot help confirm a tentative track, so new targets take longer to appear (see the decomposition above) unless `share_tentative` is on.
- **Delays and stale information:** messages carry the state at the current step, and links are instantaneous here. Real links add latency, which would require out-of-sequence handling.
