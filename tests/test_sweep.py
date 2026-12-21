import math

from swarmtrack.experiments.compare import bonferroni_z
from swarmtrack.experiments.runner import Config, run_many, run_once
from swarmtrack.experiments.sweep import save_table, sweep, sweep_table
from swarmtrack.viz import plots

GRID = {"n_confirm": [2, 3], "max_miss_confirmed": [3, 5]}
BASE = Config(n_steps=40)


def test_sweep_grid_shape_and_same_seeds_per_cell():
    cells = sweep(BASE, GRID, n_runs=3, seed=4, n_jobs=1)
    assert [p for p, _ in cells] == [
        {"n_confirm": 2, "max_miss_confirmed": 3},
        {"n_confirm": 2, "max_miss_confirmed": 5},
        {"n_confirm": 3, "max_miss_confirmed": 3},
        {"n_confirm": 3, "max_miss_confirmed": 5},
    ]
    params, runs = cells[3]
    assert runs == run_many(Config(n_steps=40, **params), 3, 4)  # same seeds as a plain run


def test_sweep_table_reference_and_bonferroni_ci_wider():
    cells = sweep(BASE, GRID, n_runs=4, seed=0, n_jobs=1)
    ref = {"n_confirm": 3, "max_miss_confirmed": 5}
    rows = sweep_table(cells, reference=ref)
    assert len(rows) == 4 * len(run_once(Config(n_steps=40), 0))
    for r in rows:
        if {k: r[k] for k in ref} == ref:
            assert r["diff"] == 0.0
        elif not math.isnan(r["diff_ci"]) and r["diff_ci"] > 0:
            z = bonferroni_z(3 * len(run_once(Config(n_steps=40), 0)))
            assert math.isclose(r["diff_ci_bonf"], r["diff_ci"] * z / 1.96)
            assert r["diff_ci_bonf"] > r["diff_ci"]


def test_tiny_sweep_writes_csv_and_png(tmp_path):
    rows = sweep_table(sweep(BASE, GRID, n_runs=3, seed=0, n_jobs=1))
    assert save_table(rows, tmp_path / "t.csv").stat().st_size > 0
    plots.save(plots.heatmap(rows, "max_miss_confirmed", "n_confirm", "ospa"), tmp_path / "h.png")
    plots.save(plots.lines(rows, "max_miss_confirmed", "n_confirm", "ospa"), tmp_path / "l.png")
    assert (tmp_path / "h.png").stat().st_size > 1000 and (tmp_path / "l.png").stat().st_size > 1000
