from swarmtrack.experiments.runner import Config, run_many, summarize

res = summarize(run_many(Config(), n_runs=50))
for k, (m, ci) in res.items():
    print(f"{k:12s} {m:7.2f} ± {ci:.2f}")



