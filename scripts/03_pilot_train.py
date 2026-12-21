# Pilot training: the same model trained on growing subsets of the 1k pilot runs.
# Gate: if validation error is still falling at the full pilot set, generate more data.
# Run from the repo root: python scripts/03_pilot_train.py
# Safe to stop and rerun: each size checkpoints, and finished sizes are skipped.
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/03_pilot_train")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {
    "train_cells": [25, 50, 100, 180],  # 180 is every training cell in the pilot
    "d_model": 128,
    "n_layers": 4,
    "n_heads": 4,
    "delta_max_per_s": 0.0005,  # 0.05% per second, so a 10% error takes about 200 s to remove
    "steps": 3000,
    "batch_size": 128,
    "lr": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 200,
    "ramp_frac": 0.2,
    "lambda_max": 0.1,
    "lambda_voltage": 0.1,
    "lambda_correction": 0.01,
    "val_every": 250,
    "ckpt_every": 100,
    "seed": 0,
}

# ---------------------------------------------------------------- data

runs, cells = data.load_sim_cells("data/sim/pilot")
print(f"{len(runs)} simulated runs from {len(cells)} cells; fitting circuit models...")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_runs = [r for r in runs if data.is_sim_test(r)]
val_batch = train.make_batch(val_runs, 512, np.random.default_rng(1234))
print(f"{len(train_runs)} training runs, {len(val_runs)} validation runs (cells held out), 512 fixed validation windows")

# a fixed random order of training cells, so each subset contains the smaller ones
train_cell_ids = sorted({r["cell_id"] for r in train_runs})
order = np.random.default_rng(0).permutation(train_cell_ids)

# ---------------------------------------------------------------- learning curve

results_path = OUT / "results.csv"
results = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []
done = {r["train_cells"] for r in results}

for n_cells in config["train_cells"]:
    if n_cells in done:
        print(f"\n{n_cells} cells: already done")
        continue
    keep = set(order[:n_cells].tolist())
    subset = [r for r in train_runs if r["cell_id"] in keep]
    hours = sum(len(r["t"]) for r in subset) / 3600
    print(f"\n{n_cells} cells, {len(subset)} runs, {hours:.0f} hours")

    torch.manual_seed(config["seed"])
    model = SocFilter(Encoder(config["d_model"], config["n_layers"], config["n_heads"]),
                      config["d_model"], config["delta_max_per_s"]).to(device)
    log = train.train(model, subset, val_batch, config, OUT / f"cells_{n_cells}")
    final, best = log.iloc[-1], log.loc[log.val_rmse.idxmin()]
    results.append({"train_cells": n_cells, "train_runs": len(subset), "train_hours": hours,
                    "final_val_rmse": final.val_rmse, "final_val_rmse_settled": final.val_rmse_settled,
                    "final_val_max_settled": final.val_max_settled, "best_val_rmse": best.val_rmse,
                    "best_step": best.step, "cc_rmse": final.cc_rmse})
    pd.DataFrame(results).to_csv(results_path, index=False)

# ---------------------------------------------------------------- summary

results = pd.DataFrame(results).sort_values("train_cells")
print("\nLearning curve (validation on held-out simulated cells, corrupted inputs, ±30% starts)")
show = results.copy()
for c in ["final_val_rmse", "final_val_rmse_settled", "final_val_max_settled", "best_val_rmse", "cc_rmse"]:
    show[c] = (show[c] * 100).round(2)
print(show.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(results.train_runs, results.final_val_rmse * 100, "o-", label="RMSE, whole unroll")
ax.plot(results.train_runs, results.final_val_rmse_settled * 100, "s-", label="RMSE, last two thirds")
ax.set(xscale="log", xlabel="training runs (1 h each)", ylabel="validation RMSE (%)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "learning_curve.png", dpi=120)
print(f"\nSaved to {OUT}")
