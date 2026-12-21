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
