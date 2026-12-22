# Sharing evidence: look outcomes and unconfirmed tracks

**Code:** `src/swarmtrack/swarm/evidence.py`; `DecentralizedConfig(share_looks=..., share_tentative=...)`, two independent flags, both off by default. Studies: `examples/compare_shared_evidence.py` (the messages) and `examples/evidence_robustness.py` (imperfect links, and the re-acceptance rule).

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
- **Refuted tracks stay out.** A node that has dropped a neighbour's track after misses takes it back only if the neighbour has hit it again since. Otherwise every message would bring the track back and the beam would be wasted on it again. The effect of this rule is measured below; `reaccept_needs_hit=False` switches it off for that ablation.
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

## Imperfect links
`uv run python examples/evidence_robustness.py links 200 36 9` (`docs/results/evidence_links*`): same scenario, 200 paired runs, fresh seed 36, OSPA in metres. The central tracker receives every measurement whatever the links, so it is a fixed reference (31.30 ± 0.47 m). \* = Bonferroni-significant over 308 comparisons.

| links | neither − central | both − central | both − neither |
|---|---|---|---|
| perfect | +15.30 ± 0.50\* | **−0.10 ± 0.29** | −15.39 ± 0.55\* |
| range 10 km | +15.59 ± 0.50\* | **+0.41 ± 0.23** | −15.18 ± 0.55\* |
| dropout 0.2 | +15.76 ± 0.52\* | +1.95 ± 0.29\* | −13.80 ± 0.53\* |
| dropout 0.5 | +16.83 ± 0.50\* | +5.83 ± 0.32\* | −10.99 ± 0.44\* |
| range 8 km, 6 km | +49.12 ± 0.89\* | +49.12 ± 0.89\* | 0 |

- **The match to the central tracker holds only with reliable links.** It is confirmed on this fresh seed for perfect links. With lost messages it is gone: +2.0 m at 20% and +5.8 m at 50%. The messages are still worth having: they remove 11 to 14 m of the gap.
- **Lost messages hurt the new scheme more than the old one.** 50% dropout costs +5.93 ± 0.36 m with both messages and +1.53 ± 0.16 m without. Two thirds of that is false tracks (+3.93 ± 0.27 m\*). The likely reason is that a confirmed track is sent again every step, so losing one message matters little, while a look outcome is sent once: a lost miss is never counted.
- **More beam time goes to clutter** as messages are lost: 21.8% with perfect links, 25.4% at 20% and 29.1% at 50%.
- **Range acts through who is connected.** The drones start 8.02 km from the radar node and 11.3 km from each other. At 10 km only the drone–drone link is lost, and that costs little (+0.50 ± 0.27 m, not significant after correction). At 8 km and 6 km both drones are cut off for the whole run and the two rows are identical. We expected links at 8 km to come and go as the drones move, but a drone without tracks has nothing to fly towards, so it holds its position and never comes into range.
- **Consistency:** NEES stays between 6.0 and 6.3 for every connected case.

## Does the re-acceptance rule matter?
`uv run python examples/evidence_robustness.py rule 200 37 3` (`docs/results/evidence_rule*`): both messages, without the rule minus with it, 200 paired runs, fresh seed 37, 22 comparisons.

| without − with the rule | perfect links | dropout 0.5 |
|---|---|---|
| OSPA [m] | +0.69 ± 0.29\* | +0.22 ± 0.16 |
| – false | +0.88 ± 0.20\* | +0.19 ± 0.14 |
| – missed | −0.62 ± 0.20\* | −0.08 ± 0.09 |
| – localization | +0.38 ± 0.07\* | +0.10 ± 0.06\* |
| confirmation delay [s] | −0.33 ± 0.14\* | −0.10 ± 0.09 |
| beam time on clutter [points] | +6.0 ± 0.3\* | +2.0 ± 0.2\* |

- **The rule helps, but it is a detail:** 0.7 m of OSPA against the 15 m of the messages themselves. Its main effect is the intended one: beam time on clutter is 22.1% with it and 28.2% without.
- **It has a price:** a real target whose new track was dropped after unlucky misses is confirmed 0.3 s later on average, and the missed part is 0.6 m larger.
- With 50% dropout the OSPA effect is not significant after correction.

## Limits
- One scenario with three platforms and equal P_d. Larger swarms and unequal sensors were not tested. Dropout and range were tested separately, not together, and there is no message delay.
- A look is matched to a local track by state (track-to-track association), so near a real target a miss can be charged to the wrong track.
- The receiver trusts the sender's field-of-view test: it does not check that the beam also covered its own estimate of the track.
- Deletion and confirmation are still counters, not an existence probability.
- More messages per step; the extra bandwidth was not measured.
