# How much does transfer gain from more simulated cells? Backbones pretrained on the first
# 500, 1000, 5000 and 10,000 cells of 02e's set (nested: cell ids below N), with 04's config and
# seed, so the number of cells is the only change. 04 (200 cells, the pilot) and 04c (2000) are
# the other two points. All sizes get 04's 6000 steps, the same compute, so this is diversity at a
# fixed update budget. (A 3x-longer 10,000-cell run was dropped on outside review: one corner of a
# data x compute grid can't separate the two, and its GPU time went to controls instead.)
# Every backbone is scored on the same held-out windows (04c's: cells with id % 10 == 0 below
# 2000, never trained on by any size). 05h fine-tunes them on real cells. Added on the MI300X
# droplet (December 19), after the Panasonic protocol was frozen, so post hoc there.
# Run from the repo root after 02e: python scripts/04d_pretrain_scaling.py
# Safe to stop and rerun: training resumes from its checkpoint. Several copies can run at once
# (train.claim), each taking a different size.
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/04d_pretrain_scaling")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"steps": 6000, "batch_size": 128, "lr": 3e-4, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100, "seed": 0}
sizes = [("c500", 500, 6000), ("c1000", 1000, 6000), ("c5000", 5000, 6000), ("c10000", 10000, 6000)]

large, _ = data.load_sim_cells("data/sim/large")
train.add_sim_ecm(large)
val_batch = train.make_batch([r for r in large if data.is_sim_test(r)], 512, np.random.default_rng(1234))
xl_ready = len(list(Path("data/sim/xl").glob("cell_*.npz"))) >= 10000
xl = None

for name, n_cells, steps in sizes:
    out_dir = OUT / name
    if (out_dir / "backbone.pt").exists():
        continue
    if n_cells > 2000 and not xl_ready:
        print(f"{name}: 02e's simulations not finished yet, skipped")
        continue
    lock = out_dir / "backbone" / "lock"
    if lock.exists():  # a live worker in this container has it: skip before loading 10,000 cells
        host, pid = (lock.read_text().split() + ["", "0"])[:2]
        try:
            os.kill(int(pid), 0)
            if host == socket.gethostname():
                print(f"{name}: another worker has it, skipped")
                continue
        except OSError:
            pass
    if n_cells > 2000 and xl is None:
        xl, _ = data.load_sim_cells("data/sim/xl")
        train.add_sim_ecm(xl)
    runs = large if n_cells <= 2000 else xl
    train_runs = [r for r in runs if r["cell_id"] < n_cells and not data.is_sim_test(r)]
    print(f"\n{name}: {len(train_runs)} training runs from {n_cells} cells, {steps} steps")
    torch.manual_seed(config["seed"])
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    warmup = config["warmup_steps"] * steps // 6000
    if train.train(model, train_runs, val_batch, {**config, "steps": steps, "warmup_steps": warmup},
                   out_dir / "backbone") is not None:
        torch.save(model.state_dict(), out_dir / "backbone.pt")

# every finished backbone on the shared held-out windows
rows = []
for name, path, n_cells in [("04", "results/04_pretrain/backbone.pt", 200),
                            ("04c", "results/04c_pretrain_large/backbone.pt", 2000)] + \
                           [(n, OUT / n / "backbone.pt", c) for n, c, _ in sizes]:
    if not Path(path).exists():
        continue
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    r = train.evaluate_windows(model, val_batch, device)
    rows.append({"backbone": name, "n_cells": n_cells, "val_rmse": r["val_rmse"] * 100,
                 "val_rmse_settled": r["val_rmse_settled"] * 100})
table = pd.DataFrame(rows)
table.to_csv(OUT / "held_out_sim.csv", index=False)
print("\nHeld-out simulated cells (%):")
print(table.round(2).to_string(index=False))
