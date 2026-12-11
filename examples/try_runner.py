from swarmtrack.core.rng import make_rng
from swarmtrack.experiments.runner import Config, run_once

print(run_once(Config(), make_rng(0)))
print(run_once(Config(), make_rng(0)))
