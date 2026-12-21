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

## Failure modes
- **Wrong associations propagate:** a node fuses two different targets, then shares the result.
- **CI is conservative,** so fused tracks are less precise than a centralized tracker would make them.
- **Delays and stale information:** messages carry the state at the current step, and links are instantaneous here. Real links add latency, which would require out-of-sequence handling.
