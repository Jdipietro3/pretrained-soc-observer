# Ten times the pilot's simulations: 2000 randomized cells × 5 one-hour drive runs. Same seed
# and cell numbering as the pilot, so cells 0-199 are the pilot's own (copied, not re-run) and
# the large set contains it. For 04c: does a backbone pretrained on 10x more simulated cells
# transfer better? Run on the MI300X droplet's spare CPU cores (December 18), in a plain
# Python 3.12 env with PyBaMM 26.12 (the GPU image's Python 3.14 has no PyBaMM wheels).
# Run from the repo root: python scripts/02d_simulate_large.py
# Safe to stop and rerun: finished cells are skipped.
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

config = {
    "n_cells": 2000,
    "runs_per_cell": 5,
    "seed": 0,  # the pilot's, so cell i here is the pilot's cell i
    "processes": 12,  # the GPU workers use the other cores
    "out_dir": Path("data/sim/large"),
}


def simulate_one_cell(cell_id):
    from soc_observer import simulate  # imported in the worker so the parent never loads PyBaMM

    rng = np.random.default_rng([config["seed"], cell_id])
    cell = simulate.random_cell(rng, cell_id)
    t0 = time.time()
    runs, failures = simulate.simulate_cell(cell, config["runs_per_cell"], rng)
    data.save_sim_cell(config["out_dir"] / f"cell_{cell_id:05d}.npz", cell, runs, failures)
    return cell_id, len(runs), len(failures), time.time() - t0


if __name__ == "__main__":
    config["out_dir"].mkdir(parents=True, exist_ok=True)
    for path in Path("data/sim/pilot").glob("cell_*.npz"):
        if not (config["out_dir"] / path.name).exists():
            shutil.copy(path, config["out_dir"] / path.name)
    todo = [i for i in range(config["n_cells"]) if not (config["out_dir"] / f"cell_{i:05d}.npz").exists()]
    print(f"{config['n_cells'] - len(todo)} cells already done, {len(todo)} to go")
    t_start = time.time()
    with Pool(config["processes"]) as pool:
        for k, (cell_id, n_ok, n_fail, secs) in enumerate(pool.imap_unordered(simulate_one_cell, todo), 1):
            elapsed = time.time() - t_start
            if k % 20 == 0 or k == len(todo):
                print(f"cell {cell_id:4d}: {n_ok} runs, {n_fail} failed, {secs:5.1f} s"
                      f"   [{k}/{len(todo)}, {elapsed / 60:.1f} min elapsed, {elapsed / k * (len(todo) - k) / 60:.1f} min left]")
    runs, cells = data.load_sim_cells(config["out_dir"])
    n_fail = sum(len(c["failures"]) for c in cells)
    print(f"\n{len(runs)} runs from {len(cells)} cells; {n_fail} attempts failed or were too short")
