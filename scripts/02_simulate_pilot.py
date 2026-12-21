# Pilot simulation: 200 randomized cells x 5 one-hour drive runs = 1000 runs.
# Measures seconds per run and where the solver fails, and checks the simulated cells
# look like HG2 (effective resistance and temperature rise by temperature).
# Gate: simulations look like HG2, and the cost of 100k runs is known.
# Run from the repo root: python scripts/02_simulate_pilot.py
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
    "seed": 0,
    "processes": 8,  # one per physical core
    "out_dir": Path("data/sim/pilot"),
}
OUT = Path("results/02_simulate_pilot")


def simulate_one_cell(cell_id):
    from soc_observer import simulate  # imported in the worker so the parent never loads PyBaMM

    rng = np.random.default_rng([config["seed"], cell_id])
    cell = simulate.random_cell(rng, cell_id)
    t0 = time.time()
    runs, failures = simulate.simulate_cell(cell, config["runs_per_cell"], rng)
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

    todo = [i for i in range(config["n_cells"]) if not (config["out_dir"] / f"cell_{i:05d}.npz").exists()]
    print(f"{config['n_cells'] - len(todo)} cells already done, {len(todo)} to go")
    t_start = time.time()
    with Pool(config["processes"]) as pool:
        for k, (cell_id, n_ok, n_fail, secs) in enumerate(pool.imap_unordered(simulate_one_cell, todo), 1):
            elapsed = time.time() - t_start
            print(f"cell {cell_id:4d}: {n_ok} runs, {n_fail} failed, {secs:5.1f} s"
                  f"   [{k}/{len(todo)}, {elapsed / 60:.1f} min elapsed, {elapsed / k * (len(todo) - k) / 60:.1f} min left]")
    wall = time.time() - t_start

    # ------------------------------------------------------------ cost and failures

    runs, cells = data.load_sim_cells(config["out_dir"])
    failures = pd.DataFrame([f for c in cells for f in c["failures"]])
    print(f"\n{len(runs)} runs from {len(cells)} cells; {len(failures)} attempts failed or were too short")
    if todo:
        per_run = wall * config["processes"] / (len(todo) * config["runs_per_cell"])
        print(f"{per_run:.1f} CPU-seconds per attempted run. 100k runs on {config['processes']} processes: "
              f"about {100_000 * per_run / config['processes'] / 3600:.0f} hours")
    if len(failures):
        failures["temp_bin"] = pd.cut(failures.ambient_c, [-21, -10, 0, 15, 30, 46])
        print(failures.groupby(["temp_bin", "reason"], observed=True).size().unstack(fill_value=0))
    print("Run length (min):", pd.Series([len(r["t"]) / 60 for r in runs]).describe().round(1).to_dict())

    # ------------------------------------------------------------ does it look like HG2?

    hg2 = data.hg2_drive_runs()
    rows = [{"source": "sim", "ambient_c": r["ambient_c"], "r_app": apparent_resistance(r),
             "t_rise": r["T"].max() - r["T"][0], "mean_abs_c": np.mean(np.abs(r["I"])) / r["q_nom"]} for r in runs]
    rows += [{"source": "HG2", "ambient_c": r["ambient_c"], "r_app": apparent_resistance(r),
              "t_rise": r["T"].max() - r["T"][0], "mean_abs_c": np.mean(np.abs(r["I"])) / r["q_nom"]} for r in hg2]
    look = pd.DataFrame(rows)
    look.to_csv(OUT / "sim_vs_hg2.csv", index=False)
    look["temp_bin"] = pd.cut(look.ambient_c, [-21, -15, -5, 5, 15, 30, 46])
    print("\nApparent resistance (mΩ·Ah), temperature rise (°C) and mean |C-rate|, by ambient temperature")
    print(look.groupby(["temp_bin", "source"], observed=True)[["r_app", "t_rise", "mean_abs_c"]]
          .median().unstack().round(3))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for source, colour in [("sim", "tab:blue"), ("HG2", "k")]:
        d = look[look.source == source]
        axes[0].scatter(d.ambient_c, d.r_app * 1000, s=8 if source == "sim" else 30, c=colour, label=source, alpha=0.6)
        axes[1].scatter(d.mean_abs_c, d.t_rise, s=8 if source == "sim" else 30, c=colour, label=source, alpha=0.6)
    axes[0].set(xlabel="ambient temperature (°C)", ylabel="apparent resistance (mΩ·Ah)", yscale="log")
    axes[1].set(xlabel="mean |C-rate| over the run", ylabel="temperature rise (°C)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "sim_vs_hg2.png", dpi=120)

    # a few example runs next to an HG2 file
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for r in runs[:4] + [next(h for h in hg2 if h["name"] == "25degC_Mixed1")]:
        label = f"{r['name']} ({r['ambient_c']:.0f} °C)"
        axes[0].plot(r["t"] / 60, r["I"] / r["q_nom"], lw=0.6, label=label)
        axes[1].plot(r["t"] / 60, r["V"], lw=0.8)
        axes[2].plot(r["t"] / 60, r["soc"], lw=0.8)
    axes[0].set_ylabel("C-rate")
    axes[1].set_ylabel("V")
    axes[2].set(ylabel="SoC", xlabel="minutes", xlim=(0, 60))
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "example_runs.png", dpi=120)
    print(f"\nSaved plots and sim_vs_hg2.csv to {OUT}")
