"""Save and load Monte Carlo results: one CSV row per run plus JSON metadata."""

import csv
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

from swarmtrack.experiments.runner import summarize


def config_to_dict(cfg):
    """Config dataclass as plain JSON types (classes become their names)."""
    out = {}
    for key, value in dataclasses.asdict(cfg).items():
        if isinstance(value, type):
            value = value.__name__
        elif isinstance(value, tuple):
            value = list(value)
        out[key] = value
    return out


def git_revision():
    """Current commit hash, with "-dirty" if there are uncommitted changes."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return rev + ("-dirty" if dirty else "")


def command_line():
    """The running command with repo paths relative and any other home path as ``~``, so
    published result files never contain a local path."""
    command = " ".join([Path(sys.executable).name, *sys.argv])
    root = Path(__file__).resolve().parents[3]  # src layout: <root>/src/swarmtrack/experiments
    return command.replace(f"{root}/", "").replace(str(Path.home()), "~")


def save_results(stem, runs, cfg, seed, extra=None):
    """Write ``<stem>.csv`` (one row per run) and ``<stem>.json`` (everything to re-run it).

    The JSON holds the command line, git revision, seed, number of runs, the config,
    the per-metric (mean, 95% CI) summary and any ``extra`` entries.
    Returns the two paths.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # not with_suffix: it would cut a stem like "run_q0.5" down to "run_q0"
    csv_path, json_path = Path(f"{stem}.csv"), Path(f"{stem}.json")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", *runs[0]])
        writer.writeheader()
        for i, r in enumerate(runs):
            writer.writerow({"run": i, **r})

    meta = {
        "command": command_line(),
        "git": git_revision(),
        "seed": seed,
        "n_runs": len(runs),
        "config": config_to_dict(cfg),
        "summary": {k: {"mean": m, "ci95": c} for k, (m, c) in summarize(runs).items()},
        **(extra or {}),
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    return csv_path, json_path


def load_results(stem):
    """Inverse of ``save_results``: returns ``(runs, meta)``."""
    stem = Path(stem)
    with open(f"{stem}.csv", newline="") as f:
        runs = [{k: float(v) for k, v in row.items() if k != "run"} for row in csv.DictReader(f)]
    with open(f"{stem}.json") as f:
        meta = json.load(f)
    return runs, meta
