# Two more pretraining seeds for the 19k GRU head, which is the best method at one real file on
# both cells but rested on one pretraining run (04f, seed 0). Same config as 04f except the seed.
# Added after outside feedback on the paper (December 19). Post hoc on both cells.
# Needs 02d's 2000 simulated cells in data/sim/large. The droplet that made them is gone, so they
# are regenerated here with the same seed and PyBaMM version (26.12). The laptop rebuild gave 8224
# usable runs against the droplet's 8225 (one borderline run fell the other side of the 20-minute
# cutoff). That one run reshuffles the 512 held-out windows, and the held-out score of a fixed
# model moves by about 0.27 points (sd) between window samples, so the check below compares
# against that spread, not against zero. Seed 0 is also rerun here on the rebuilt set, to measure
# how much the rebuild and the different GPU move a fine-tuned result on its own.
# Run from the repo root after 02d: python scripts/04h_pretrain_gru_seeds.py
# Safe to stop and rerun: training resumes from its checkpoint.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, RawTokens, SocFilter

OUT = Path("results/04h_pretrain_gru_seeds")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"steps": 6000, "batch_size": 128, "lr": 1e-3, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100}
gru_head = lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False)
seeds = [1, 2, 0]  # 0 last: the rebuilt rerun of 04f's seed

runs, _ = data.load_sim_cells("data/sim/large")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_batch = train.make_batch([r for r in runs if data.is_sim_test(r)], 512, np.random.default_rng(1234))

# ---------------------------------------------------------------- is the rebuilt set the droplet's?

droplet = pd.read_csv("results/04f_pretrain_small/held_out_sim.csv").set_index("backbone").val_rmse_settled
checks = []
spread = {}
for name, path, build in [("04c (835k)", "results/04c_pretrain_large/backbone.pt",
                           lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False)),
                          ("gru_head", "results/04f_pretrain_small/gru_head/backbone.pt", gru_head)]:
    model = build().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    now = train.evaluate_windows(model, val_batch, device)["val_rmse_settled"] * 100
    resampled = [train.evaluate_windows(model, train.make_batch([r for r in runs if data.is_sim_test(r)], 512,
                 np.random.default_rng(s)), device)["val_rmse_settled"] * 100 for s in range(1, 8)]
    checks.append({"backbone": name, "droplet": droplet[name], "rebuilt": now, "difference": now - droplet[name],
                   "window_sample_sd": float(np.std(resampled))})
checks = pd.DataFrame(checks)
checks.to_csv(OUT / "rebuild_check.csv", index=False)
print(f"{len(runs)} usable simulated runs (droplet: 8225)")
print(checks.round(4).to_string(index=False))
if abs(len(runs) - 8225) > 10 or (checks.difference.abs() > checks.window_sample_sd).any():
    sys.exit("The rebuilt simulated set differs from the droplet's by more than sampling noise. Stopping.")

# ---------------------------------------------------------------- pretrain

for seed in seeds:
    if (OUT / f"seed{seed}" / "backbone.pt").exists():
        continue
    print(f"\nGRU head, pretraining seed {seed}, {len(train_runs)} training runs")
    torch.manual_seed(seed)
    model = gru_head().to(device)
    if train.train(model, train_runs, val_batch, {**config, "seed": seed}, OUT / f"seed{seed}" / "backbone") is not None:
        torch.save(model.state_dict(), OUT / f"seed{seed}" / "backbone.pt")

rows = [{"backbone": "04f seed 0 (droplet, scored on the rebuilt windows)",
         "val_rmse_settled": checks.set_index("backbone").rebuilt["gru_head"]}]
for seed in seeds:
    path = OUT / f"seed{seed}" / "backbone.pt"
    if path.exists():
        model = gru_head().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        rows.append({"backbone": f"seed {seed}" + (" (rebuilt rerun)" if seed == 0 else ""),
                     "val_rmse_settled": train.evaluate_windows(model, val_batch, device)["val_rmse_settled"] * 100})
table = pd.DataFrame(rows)
table.to_csv(OUT / "held_out_sim.csv", index=False)
print("\nHeld-out simulated cells, settled RMSE (%):")
print(table.round(3).to_string(index=False))
