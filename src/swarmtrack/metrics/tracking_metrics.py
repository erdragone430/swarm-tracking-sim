import numpy as np


def continuity(alive, matches):
    """alive: list of sets of ids; matches: list of dicts {truth_id: track_id}.
    Returns {truth_id: fraction of alive steps in which it is matched}."""
    alive_count, matched_count = {}, {}
    for ids, m in zip(alive, matches, strict=True):
        for i in ids:
            alive_count[i] = alive_count.get(i, 0) + 1
            if i in m:
                matched_count[i] = matched_count.get(i, 0) + 1
    return {i: matched_count.get(i, 0) / alive_count[i] for i in alive_count}


def id_switches(matches):
    """Total number of times a target's matched track id changes."""
    last = {}
    switches = 0
    for m in matches:
        for truth_id, track_id in m.items():
            if truth_id in last and last[truth_id] != track_id:
                switches += 1
            last[truth_id] = track_id
    return switches


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else float("nan")


def false_tracks(n_confirmed, matches):
    """Mean over steps of confirmed tracks not matched to any truth.

    n_confirmed: list of the number of confirmed tracks per step;
    matches: list of dicts {truth_id: track_id} per step.
    """
    if not n_confirmed:
        return float("nan")
    return float(np.mean([n - len(m) for n, m in zip(n_confirmed, matches, strict=True)]))


def confirmation_delay(alive, matches):
    """{truth_id: steps from the first step the target is alive to the first step it is
    matched to a confirmed track}, NaN if it is never matched.

    With n_confirm = 3 and detections every scan the minimum delay is 2 steps.
    """
    first_alive, first_match = {}, {}
    for k, (ids, m) in enumerate(zip(alive, matches, strict=True)):
        for i in ids:
            first_alive.setdefault(i, k)
        for i in m:
            first_match.setdefault(i, k)
    return {i: first_match.get(i, np.nan) - k0 for i, k0 in first_alive.items()}
