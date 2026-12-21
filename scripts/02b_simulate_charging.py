# The same pilot as 02, but with plug-in charging stops mixed into the drive profiles
# (constant current, 0.2 to 1C, 5 to 30 minutes, kept under 95% SoC). New cells with new
# ids, so they never overlap 02's cells. Used to test whether the model handles recharging
# and whether training on it helps.
# Run from the repo root: python scripts/02b_simulate_charging.py
# Safe to stop and rerun: finished cells are skipped.
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

config = {
    "n_cells": 200,
    "runs_per_cell": 5,
    "seed": 1,
    "first_cell_id": 1000,
    "processes": 6,  # leaves cores for GPU training running alongside
    "out_dir": Path("data/sim/pilot_charge"),
}
OUT = Path("results/02b_simulate_charging")


def simulate_one_cell(cell_id):
    from soc_observer import simulate  # imported in the worker so the parent never loads PyBaMM

    rng = np.random.default_rng([config["seed"], cell_id])
    cell = simulate.random_cell(rng, cell_id)
    t0 = time.time()
    runs, failures = simulate.simulate_cell(cell, config["runs_per_cell"], rng, charge=True)
    data.save_sim_cell(config["out_dir"] / f"cell_{cell_id:05d}.npz", cell, runs, failures)
    return cell_id, len(runs), len(failures), time.time() - t0


def apparent_resistance(run):
    """Least-squares (OCV - V) / I over a run, in ohm-Ah so cells of different capacity compare."""
    drop = np.interp(run["soc"], run["ocv_soc"], run["ocv_v"]) - run["V"]
    return float(np.sum(drop * run["I"]) / np.sum(run["I"] ** 2) * run["q_nom"])


if __name__ == "__main__":
    config["out_dir"].mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ simulate

    ids = range(config["first_cell_id"], config["first_cell_id"] + config["n_cells"])
    todo = [i for i in ids if not (config["out_dir"] / f"cell_{i:05d}.npz").exists()]
    print(f"{config['n_cells'] - len(todo)} cells already done, {len(todo)} to go")
    t_start = time.time()
    with Pool(config["processes"]) as pool:
        for k, (cell_id, n_ok, n_fail, secs) in enumerate(pool.imap_unordered(simulate_one_cell, todo), 1):
            elapsed = time.time() - t_start
            print(f"cell {cell_id:4d}: {n_ok} runs, {n_fail} failed, {secs:5.1f} s"
                  f"   [{k}/{len(todo)}, {elapsed / 60:.1f} min elapsed, {elapsed / k * (len(todo) - k) / 60:.1f} min left]")
    wall = time.time() - t_start

        # ------------------------------------------------------------ what the charging looks like

    runs, cells = data.load_sim_cells(config["out_dir"])
    charge_s = [np.sum(r["I"] < -0.05 * r["q_nom"]) for r in runs]
    print(f"\n{len(runs)} runs from {len(cells)} cells, {sum(len(c['failures']) for c in cells)} attempts dropped")
    print(f"{np.mean(np.array(charge_s) > 300) * 100:.0f}% of runs charge for over 5 minutes; "
          f"median charging time {np.median(charge_s) / 60:.0f} min")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for r in runs[:4]:
        axes[0].plot(r["t"] / 60, r["I"] / r["q_nom"], lw=0.6, label=f"{r['name']} ({r['ambient_c']:.0f} °C)")
        axes[1].plot(r["t"] / 60, r["soc"], lw=0.8)
    axes[0].set_ylabel("C-rate")
    axes[1].set(ylabel="SoC", xlabel="minutes")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "example_runs.png", dpi=120)
