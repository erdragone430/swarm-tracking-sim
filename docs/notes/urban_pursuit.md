# Urban pursuit

**Code:** `src/swarmtrack/urban/` (`citymap.py`: random maps, line of sight, routes; `pursuit.py`: targets, cameras, tracking, decisions, flight; `view.py`: the GIF). Study: `examples/urban_study.py`. Demo: `uv run swarmtrack demo --scenario urban`.

## Expectations, written before the reporting runs

Everything was tuned on maps and runs with seeds of 1000 and above. Those runs already hint at the answers, so these are informed guesses, not blind ones. The reporting runs use maps with seeds 100 to 639, which nobody has looked at.

1. **One-to-one against nearest target:** by far the largest step. Time in view roughly doubles, because without coordination several drones chase the same target. Swaps are fewer.
2. **Line-of-sight planning:** +5 to +10 points of time in view in the city, less in the suburb.
3. **Sharing detections:** small. At most +2 points of time in view in the city, probably not significant after correction. If it helps, it helps by keeping identities: fewer swaps, and more time on the assigned target.
4. **90 degree cameras:** a few points less time in view than all-round cameras. Sharing should matter less, because drones that look at their own target rarely see another one.
5. **IMM:** no significant difference from the constant-velocity filter.
6. **3 drones, 5 targets:** one target per drone gives more average time in view (about 60% against 50%), but its worst-covered target is seen much less.
7. **Density:** every method loses time in view as buildings are added. Line-of-sight planning gains nothing in the open field and most in the dense city.
8. **Speed:** the full method holds up to about 0.6 times the drones' top speed, then falls. "Breaks down" is fixed here as the lowest ratio at which its mean time in view is more than 10 points below its value at ratio 0.3.
9. **Safety:** no collisions and no violations of the safety distances, for any method.

**Cut before the sweeps started, and before any result was seen:** the full plan would have taken about 7 hours on 13 threads, and the limit was about 5. The density sweep has 3 points instead of 5 (0, 12 and 24% of the ground) and the speed sweep 4 instead of 8 (0.3, 0.6, 0.8 and 1.0). The runs per point and the main comparison are unchanged.
