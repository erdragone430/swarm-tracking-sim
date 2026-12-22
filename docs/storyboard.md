# Demo video storyboard (about 3 minutes)

Every shot uses an asset already in the repository or a command that regenerates it.
Numbers on screen must come from the [findings](notes/findings.md) (each traces to `docs/results/`).

| # | Duration | Shot | Asset / command | Voice-over (gist) |
|---|---|---|---|---|
| 1 | 0:00–0:15 | Title over the closed-loop clip | `docs/media/closed_loop.gif` | "A drone swarm that senses, decides and acts, built step by step and measured at every step." |
| 2 | 0:15–0:40 | Tracking baseline: truth, detections, clutter, tracks | `docs/media/tracking_baseline.gif` (`uv run python examples/animate_demo.py 0`) | Kalman filtering, gating and assignment in clutter; OSPA as the score. |
| 3 | 0:40–1:00 | Turning targets: constant-velocity filter vs. IMM, side by side | `docs/media/cv_vs_imm.gif` (`uv run python examples/animate_demo.py 0`) | Why the IMM exists, and what it costs on straight flight (finding 4). |
| 4 | 1:00–1:20 | Where to point the beams | `docs/figures/policies.png` | Information gain beats round robin and random; the solver hardly matters (finding 11). |
| 5 | 1:20–1:45 | Drones that move to see better | `docs/media/closed_loop.gif` (`uv run python examples/animate_closed_loop.py 0`) | Information-driven motion, collision repulsion; a modest but real gain (finding 12). |
| 6 | 1:45–2:10 | One tracker per drone | `docs/figures/swarm_simple.png` | Covariance intersection stays consistent; naive fusion does not. Connectivity matters more than link quality (findings 13, 14). |
| 7 | 2:10–2:35 | Learning the assignment | table in `docs/notes/gnn_assignment.md` | An honest negative result: the network does not beat Hungarian and is slower; under partial information it helps only in one setting (finding 15). |
| 8 | 2:35–2:55 | From pixels to tracks | `docs/media/perception_demo.gif` (`uv run python examples/perception_demo.py 50 23`) | Boxes → bearings → the same tracker; the noise is estimated with a confidence interval (finding 16). Synthetic detections; no video bundled. |
| 9 | 2:55–3:05 | Closing card | repository URL, `uv run pytest` | Reproducible: every number has its command and seed. |

Production notes: record at 1920 × 1080; scale the GIFs without smoothing; keep
captions to one line; show the command for each result on screen for one second.
