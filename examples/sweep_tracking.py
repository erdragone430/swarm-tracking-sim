from dataclasses import replace

from swarmtrack.experiments.runner import Config, run_many, summarize

n_confirms = [2, 3, 4, 5]
max_misses = [3, 5, 8, 12]

print("n_conf miss |  ospa | switches | continuity")
for nc in n_confirms:
    for mm in max_misses:
        cfg = replace(Config(), n_confirm=nc, max_miss_confirmed=mm)
        s = summarize(run_many(cfg, n_runs=50, seed=0))
        ospa, sw, cont = (s[k][0] for k in ("ospa", "id_switches", "continuity"))
        print(f"{nc:>6} {mm:>4} | {ospa:5.2f} | {sw:8.2f} | {cont:6.3f}")
