# Ablation data: the same 1000 pilot runs, but every cell has one fixed parameter set, the
# centre of the randomization ranges in simulate.random_cell. Each cell id still draws its
# parameters first (then throws them away), so the temperatures, starting SoCs and load
# profiles are exactly the pilot's. The only thing that differs from 02 is cell-to-cell
# variety, which is what 08 tests.
# Run from the repo root: python scripts/02c_simulate_fixed.py
# Safe to stop and rerun: finished cells are skipped.
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

config = {
    "n_cells": 200,
    "runs_per_cell": 5,
    "seed": 0,  # the pilot's seed, so each cell id gets the pilot's runs
    "processes": 8,
    "out_dir": Path("data/sim/fixed"),
}
# Geometric centre for log-uniform ranges, midpoint for uniform ones
FIXED = {
    "capacity_scale": 1.0, "contact_ohm_ah": 0.01,
    "diff_mult_n": 10 ** 0.5, "diff_mult_p": 10 ** 0.5, "diff_ea_n": 35e3, "diff_ea_p": 35e3,
    "j0_mult_n": 10 ** 0.5, "j0_mult_p": 10 ** 0.5, "j0_dea_n": 15e3, "j0_dea_p": 15e3,
    "elyte_mult": 3 ** 0.5, "elyte_ea": 25e3,
    "ocp_a_n": 1.0, "ocp_b_n": 0.0, "ocp_a_p": 1.0, "ocp_b_p": 0.0,
    "hyst_v": 0.01, "hyst_gamma": 1000 ** 0.5, "heat_transfer": 4500 ** 0.5,
}


def simulate_one_cell(cell_id):
    from soc_observer import simulate

    rng = np.random.default_rng([config["seed"], cell_id])
    cell = {**simulate.random_cell(rng, cell_id), **FIXED}  # draw, then overwrite: keeps the run draws aligned
    t0 = time.time()
    runs, failures = simulate.simulate_cell(cell, config["runs_per_cell"], rng)
    data.save_sim_cell(config["out_dir"] / f"cell_{cell_id:05d}.npz", cell, runs, failures)
    return cell_id, len(runs), len(failures), time.time() - t0


if __name__ == "__main__":
    config["out_dir"].mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(config["n_cells"]) if not (config["out_dir"] / f"cell_{i:05d}.npz").exists()]
    print(f"{config['n_cells'] - len(todo)} cells already done, {len(todo)} to go")
    t_start = time.time()
    with Pool(config["processes"]) as pool:
        for k, (cell_id, n_ok, n_fail, secs) in enumerate(pool.imap_unordered(simulate_one_cell, todo), 1):
            if k % 20 == 0 or k == len(todo):
                print(f"cell {cell_id:4d}: {n_ok} runs, {n_fail} failed   [{k}/{len(todo)}, "
                      f"{(time.time() - t_start) / 60:.1f} min elapsed]")

    runs, cells = data.load_sim_cells(config["out_dir"])
    pilot, _ = data.load_sim_cells("data/sim/pilot")
    print(f"\n{len(runs)} runs ({len(pilot)} in the randomized pilot); "
          f"{sum(len(c['failures']) for c in cells)} attempts failed or were too short")
