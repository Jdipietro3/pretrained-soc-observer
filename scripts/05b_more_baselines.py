# More real-data-only baselines, added after two outside reviews (Gemini, December 18):
#   scratch on every pool file (48 HG2, 33 Panasonic), at 05's 1500 steps (3 seeds) and at
#   6000 steps (1 seed), so "pretraining beats scratch" isn't just "scratch saw too few files
#   or too few steps";
#   a small model from scratch (d_model 32, one layer, 33k parameters against 835k), at every
#   file count, in case the full model simply overfits one or two files.
# Same file draws as 05 and 11. Saves checkpoints only; 09 and 13 score them.
# Run from the repo root: python scripts/05b_more_baselines.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped.
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/05b_more_baselines")
device = "cuda" if torch.cuda.is_available() else "cpu"

shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1,
          "lambda_voltage": 0.0, "lambda_correction": 0.01, "ckpt_every": 100}
# (name, model size, training config, file counts, seeds); "all" means every pool file
runs_to_do = [
    ("scratch", (128, 4, 4), {**shared, "steps": 1500, "lr": 3e-4, "warmup_steps": 150, "val_every": 1500},
     ["all"], [0, 1, 2]),
    ("scratch_long", (128, 4, 4), {**shared, "steps": 6000, "lr": 3e-4, "warmup_steps": 200, "val_every": 1500},
     ["all"], [0]),
    ("scratch_small", (32, 1, 2), {**shared, "steps": 1500, "lr": 1e-3, "warmup_steps": 150, "val_every": 1500},
     [1, 2, 4, 8, "all"], [0, 1, 2, 3, 4]),
]
cells = {"hg2": (data.hg2_drive_runs, data.is_test), "panasonic": (data.pana_drive_runs, data.pana_is_test)}

sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))

for cell, (load, is_test) in cells.items():
    pool = [r for r in load() if not is_test(r)]
    for name, (d, layers, heads), cfg, counts, seeds in runs_to_do:
        for n in counts:
            for seed in seeds:
                n_files = len(pool) if n == "all" else n
                out_dir = OUT / cell / f"n{n_files}_seed{seed}_{name}"
                ckpt = out_dir / "checkpoint.pt"
                if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == cfg["steps"]:
                    continue
                files = pool if n == "all" else [
                    pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
                print(f"\n{cell}, {name}, {n_files} files, seed {seed}")
                torch.manual_seed(seed)
                model = SocFilter(Encoder(d, layers, heads), d, 0.002, "gru", False).to(device)
                train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                            {**cfg, "seed": seed}, out_dir)
print("\nAll extra baselines trained")
