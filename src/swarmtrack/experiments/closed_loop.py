"""The closed sense -> decide -> act loop (T13c; see docs/notes/closed_loop.md).

The cycle itself lives in ``runner.simulate``, which every experiment uses, so the open
and closed loops cannot drift apart. Per step k:
  1. act:    drones fly from t - dt to t (controllers + collision avoidance)
  2. decide: tracks are predicted to t, the policy aims the beams of steerable sensors
  3. plan:   every replan_period steps, "info" drones pick new goals
  4. sense:  every sensor scheduled at k scans; the tracker updates
  5. score:  truth-to-track matching and metrics
"""

from swarmtrack.experiments.runner import simulate


def run_closed_loop(cfg, ss):
    """One closed-loop run: {"metrics": dict, "history": list of per-step dicts}.

    ss: a seed or a SeedSequence. Same ss, same result (all randomness comes from its
    named streams). The history holds truth, scans, tracks, platform positions and
    beams per step, for the animations in ``viz.animate``.
    """
    metrics, history = simulate(cfg, ss, record=True)
    return {"metrics": metrics, "history": history}
