"""Command line: ``swarmtrack demo`` (one animated run) and ``swarmtrack run`` (Monte Carlo)."""

import argparse
from pathlib import Path

from swarmtrack import demo
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import run_many, summarize


def main(argv=None):
    parser = argparse.ArgumentParser(prog="swarmtrack", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Monte Carlo runs of one config; saves CSV + JSON")
    run.add_argument("config", help="TOML file with Config fields")
    run.add_argument("--runs", type=int, default=200)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--jobs", type=int, default=-3, help="worker processes (-1 = all, -3 = all but two)"
    )
    run.add_argument("--out", help="output stem (default: results/<config name>)")
    demo_parser = sub.add_parser("demo", help="simulate one swarm run and save it as a GIF")
    demo.add_arguments(demo_parser)
    args = parser.parse_args(argv)
    if args.command == "demo":
        return demo.run(args, demo_parser.error)

    cfg = load_config(args.config)
    runs = run_many(cfg, args.runs, args.seed, n_jobs=args.jobs)
    out = args.out or f"results/{Path(args.config).stem}"
    csv_path, json_path = save_results(out, runs, cfg, args.seed)
    print(f"{args.config}: {args.runs} runs, seed {args.seed}")
    for key, (mean, ci) in summarize(runs).items():
        print(f"  {key:20s} {mean:8.3f} ± {ci:.3f}")
    print("RMSE counts only truth-track pairs matched within 100 m.")
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
