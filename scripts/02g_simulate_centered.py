# Control for the multi-chemistry backbone (04e), added on outside review: 2000 NMC811 (Chen2020)
# cells drawn with random_cell_chem, so their transport and kinetics multipliers are centred on 1
# like 02f's other chemistries, instead of shifted above 1 to match HG2's resistance as in 02-02e.
# 04g pretrains on them; comparing that backbone with 04c separates the HG2-matched resistance
# prior from chemistry variety, and comparing it with 04e's gives variety alone. Cell ids are
# 600000 + i (seed stream [0, 6, i], unused by 02f). Added on the MI300X droplet (December 19).
# Run from the repo root: python scripts/02g_simulate_centered.py
# Safe to stop and rerun: finished cells are skipped.
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

config = {"n_cells": 2000, "runs_per_cell": 5, "seed": 0, "processes": 16, "out_dir": Path("data/sim/centered")}


def simulate_one_cell(i):
    from soc_observer import simulate  # imported in the worker so the parent never loads PyBaMM

    rng = np.random.default_rng([config["seed"], 6, i])
    cell = simulate.random_cell_chem(rng, 600000 + i, "Chen2020")
    t0 = time.time()
    runs, failures = simulate.simulate_cell(cell, config["runs_per_cell"], rng)
    data.save_sim_cell(config["out_dir"] / f"cell_{600000 + i:06d}.npz", cell, runs, failures)
    return len(runs), len(failures), time.time() - t0


if __name__ == "__main__":
    config["out_dir"].mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(config["n_cells"]) if not (config["out_dir"] / f"cell_{600000 + i:06d}.npz").exists()]
    print(f"{len(todo)} cells to simulate")
    t_start = time.time()
    with Pool(config["processes"]) as pool:
        for n, (n_ok, n_fail, secs) in enumerate(pool.imap_unordered(simulate_one_cell, todo), 1):
            if n % 100 == 0 or n == len(todo):
                elapsed = time.time() - t_start
                print(f"[{n}/{len(todo)}, {elapsed / 60:.1f} min elapsed, {elapsed / n * (len(todo) - n) / 60:.1f} min left]")
    runs, cells = data.load_sim_cells(config["out_dir"])
    print(f"\n{len(runs)} runs from {len(cells)} cells; {sum(len(c['failures']) for c in cells)} attempts failed or were too short")
