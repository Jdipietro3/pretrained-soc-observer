# Simulated cells across six published chemistries for the multi-chemistry backbone (04e):
# NMC811 (Chen2020, the existing cells), NMC532 (Mohtat2020), Kokam NMC (Ecker2015), NCA
# (Kim2011), LCO (Marquis2019) and LFP (Prada2013). 400 cells each, randomized around each set as
# 02 randomizes around Chen2020 (simulate.random_cell_chem). The Chen2020 cells are 02d's cells
# 0-399, copied. Cell ids are 100000 x the set's index + i, so every tenth cell of each chemistry is
# held out (data.is_sim_test). Added on the MI300X droplet (December 19).
# Run from the repo root: python scripts/02f_simulate_multichem.py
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
    "cells_per_chemistry": 400,
    "runs_per_cell": 5,
    "seed": 0,
    "processes": 16,
    "out_dir": Path("data/sim/multichem"),
}
CHEMS = ["Chen2020", "Mohtat2020", "Ecker2015", "NCA_Kim2011", "Marquis2019", "Prada2013"]  # simulate.CHEMISTRIES order


def simulate_one_cell(job):
    from soc_observer import simulate  # imported in the worker so the parent never loads PyBaMM

    k, i = job
    rng = np.random.default_rng([config["seed"], k, i])
    cell = simulate.random_cell_chem(rng, 100000 * k + i, CHEMS[k])
    t0 = time.time()
    runs, failures = simulate.simulate_cell(cell, config["runs_per_cell"], rng)
    data.save_sim_cell(config["out_dir"] / f"cell_{100000 * k + i:06d}.npz", cell, runs, failures)
    return CHEMS[k], len(runs), len(failures), time.time() - t0


if __name__ == "__main__":
    config["out_dir"].mkdir(parents=True, exist_ok=True)
    for i in range(config["cells_per_chemistry"]):
        src, dst = Path(f"data/sim/large/cell_{i:05d}.npz"), config["out_dir"] / f"cell_{i:06d}.npz"
        if not dst.exists():
            shutil.copy(src, dst)
    todo = [(k, i) for k in range(1, len(CHEMS)) for i in range(config["cells_per_chemistry"])
            if not (config["out_dir"] / f"cell_{100000 * k + i:06d}.npz").exists()]
    print(f"{len(todo)} cells to simulate")
    t_start = time.time()
    with Pool(config["processes"]) as pool:
        for n, (chem, n_ok, n_fail, secs) in enumerate(pool.imap_unordered(simulate_one_cell, todo), 1):
            if n % 50 == 0 or n == len(todo):
                elapsed = time.time() - t_start
                print(f"{chem}: {n_ok} runs, {n_fail} failed, {secs:5.1f} s   [{n}/{len(todo)}, "
                      f"{elapsed / 60:.1f} min elapsed, {elapsed / n * (len(todo) - n) / 60:.1f} min left]")
    runs, cells = data.load_sim_cells(config["out_dir"])
    for chem in CHEMS:
        mine = [c for c in cells if c.get("chemistry", "Chen2020") == chem]
        print(f"{chem}: {sum(c['n_runs'] for c in mine)} runs from {len(mine)} cells, "
              f"{sum(len(c['failures']) for c in mine)} attempts failed or too short")
