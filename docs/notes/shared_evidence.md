# Sharing evidence: look outcomes and unconfirmed tracks

**Code:** `src/swarmtrack/swarm/evidence.py`; `DecentralizedConfig(share_looks=..., share_tentative=...)`, two independent flags, both off by default. Study: `examples/compare_shared_evidence.py`.

## Why
Nodes that exchange only confirmed tracks tell each other what they track, not what they looked at. The [OSPA decomposition](decentralized_fusion.md) of the drone scenario found two consequences of about equal size:
- a drone that looks at a clutter track and finds nothing cannot tell the radar node, so **false tracks** survive there;
- the drones never hear about unconfirmed tracks, so their beams cannot help confirm new targets, and **targets are missed** for longer.

Each flag addresses one of them.

## What is sent
- **Look outcomes** (`share_looks`): for every own scan that covered one of the node's tracks, the outcome (hit or miss), P_d, node, sensor, step, and the sender's estimate (x, P), which the receiver needs for association. Looks at unconfirmed tracks are included only if `share_tentative` is on too, so the flags stay independent.
- **Unconfirmed tracks** (`share_tentative`): (x, P) and the ids of the node's own looks that hit the track, under the same `share_window` rule as confirmed tracks.

Dropout applies to all messages of a link at once. Lost look outcomes are not sent again.

## How it is counted
- **A look is one piece of evidence.** Its id is (node, sensor, step). A track remembers which remote looks it has counted, so a look that arrives twice, or through both messages, counts once.
- **No relaying.** A node only sends its own looks. A track imported from a neighbour is not forwarded until the node's own sensor hits it, and then only the node's own hits are listed.
- **Hit:** counts towards confirmation (three hits, from any nodes) and resets the miss counter, exactly like a local hit.
- **Miss:** counts towards deletion with weight $\ln(1-q)/\ln(1-p)$, where $q$ is the look's P_d and $p$ the receiver's own. This is the ratio of the log-likelihoods of missing a target that exists, so a look with a poor sensor counts less. In the study all P_d are 0.9 and the weight is 1.
- **Refuted tracks stay out.** A node that has dropped a neighbour's track after misses takes it back only if the neighbour has hit it again since. Otherwise every message would bring the track back and the beam would be wasted on it again.
- **States:** an unconfirmed track is fused (covariance intersection) only into a local track that is also unconfirmed. It never moves a confirmed one. Looks carry no state information into the filters.

## Result
`uv run python examples/compare_shared_evidence.py 200 34 14` (`docs/results/shared_evidence*`): `configs/drones.toml` (a surveillance radar node and two drones with one beam each), dropout 0, 200 paired runs, seed 34. Decentralized values are node averages. Nothing was tuned; the variants were first run on tuning seed 1000 (40 runs) as a check.

| | centralized | neither | look outcomes | unconfirmed tracks | both |
|---|---|---|---|---|---|
| OSPA [m] | 31.68 ± 0.50 | 46.36 ± 0.65 | 37.34 ± 0.59 | 40.78 ± 0.62 | **31.41 ± 0.52** |
| – localization | 4.96 | 5.35 | 5.11 | 6.62 | 5.70 |
| – cut-off | 0.52 | 1.47 | 0.63 | 0.96 | 0.49 |
| – missed | 18.80 | 25.42 | 26.30 | 18.03 | 19.14 |
| – false | 7.40 | 14.12 | 5.30 | 15.17 | 6.08 |
| confirmation delay [s] | 9.44 ± 0.21 | 13.99 ± 0.25 | 13.99 ± 0.25 | 9.25 ± 0.20 | 9.64 ± 0.22 |
| NEES (6 is ideal) | 6.09 ± 0.10 | 6.02 ± 0.08 | 6.02 ± 0.08 | 6.08 ± 0.12 | 6.12 ± 0.11 |
| beam time on clutter tracks | 19.3% | 23.8% | 12.9% | **37.9%** | 21.5% |
| beam time idle | 24.2% | 23.8% | 25.7% | 16.1% | 18.9% |

Paired OSPA differences (\* = Bonferroni-significant over 99 comparisons):

| | vs. neither [m] | vs. centralized [m] |
|---|---|---|
| neither | – | +14.68 ± 0.44\* |
| look outcomes | −9.01 ± 0.43\* | +5.66 ± 0.34\* |
| unconfirmed tracks | −5.58 ± 0.37\* | +9.10 ± 0.46\* |
| both | −14.95 ± 0.53\* | −0.27 ± 0.26 |

- **Together, the two messages close the gap to the centralized tracker** (−0.27 ± 0.26 m, not significant after correction). This is not a win over it: the parts differ. "Both" has a smaller false part (−1.33 ± 0.18 m\*) and a larger localization part (+0.75 ± 0.07 m\*), probably because covariance intersection is conservative.
- **Each message fixes its own half.** Look outcomes cut the false part (−8.82 ± 0.42 m\*) and leave the confirmation delay unchanged (+0.00 ± 0.04 s). Unconfirmed tracks cut the missed part (−7.39 ± 0.33 m\*) and the delay (−4.74 ± 0.20 s\*). This confirms the diagnosis of the decomposition.
- **Unconfirmed tracks alone waste beams on clutter.** The share of beam time on clutter tracks rises from 23.8% to 37.9% (+14.1 ± 0.7 points\*). Part of that comes from idle beams, but the time spent on real targets also falls, from 52% to 46%. The missed part still improves enough to pay for it, but the false part gets slightly worse (+1.04 ± 0.19 m\*).
- **Look outcomes pay that cost back.** With both messages the clutter share is 21.5%, below "neither" (−2.3 ± 0.6 points\*) and slightly above centralized (+2.2 ± 0.2 points\*): a track refuted by one node is dropped by all.
- **Consistency is unaffected:** no NEES difference is significant.

"On clutter" means that the aimed track's predicted position is more than 100 m from every live target, the same cut-off as the metrics, so a very poor track of a real target also counts.

## Limits
- One scenario, perfect links, equal P_d. The effect under dropout, in larger swarms or with unequal sensors was not measured.
- A look is matched to a local track by state (track-to-track association), so near a real target a miss can be charged to the wrong track.
- The receiver trusts the sender's field-of-view test: it does not check that the beam also covered its own estimate of the track.
- Deletion and confirmation are still counters, not an existence probability.
- More messages per step; the extra bandwidth was not measured.
