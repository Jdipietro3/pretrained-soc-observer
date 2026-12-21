# The pretrained model fine-tuned on every pool file (48 HG2, 33 Panasonic). Added after 05b
# showed scratch on all 48 HG2 files (1.15%) beats pretrained on 8 (1.56%): without this run
# there's no way to say whether pretraining helps, hurts or does nothing once data is plentiful.
#   pretrained: 05's recipe exactly (500 steps, lr 1e-4), seeds 0-2, matching scratch's 3 seeds;
#   pretrained_long: 2000 steps, seed 0, four times the usual budget like scratch_long, in case
#   500 steps is too few to use 48 files.
# Saves checkpoints only; 09 and 13 score them.
# Run from the repo root: python scripts/05c_pretrained_all.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped.
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/05c_pretrained_all")
device = "cuda" if torch.cuda.is_available() else "cpu"

shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1,
          "lambda_voltage": 0.0, "lambda_correction": 0.01, "ckpt_every": 100}
runs_to_do = [
    ("pretrained", {**shared, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500}, [0, 1, 2]),
    ("pretrained_long", {**shared, "steps": 2000, "lr": 1e-4, "warmup_steps": 200, "val_every": 1000}, [0]),
]
cells = {"panasonic": (data.pana_drive_runs, data.pana_is_test), "hg2": (data.hg2_drive_runs, data.is_test)}

sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))

for cell, (load, is_test) in cells.items():
    pool = [r for r in load() if not is_test(r)]
    for name, cfg, seeds in runs_to_do:
        for seed in seeds:
            out_dir = OUT / cell / f"n{len(pool)}_seed{seed}_{name}"
            ckpt = out_dir / "checkpoint.pt"
            if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == cfg["steps"]:
                continue
            print(f"\n{cell}, {name}, all {len(pool)} files, seed {seed}")
            torch.manual_seed(seed)
            model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
            model.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
            train.train(model, train.with_circuit(pool, train.hg2_circuits(pool)), sim_val,
                        {**cfg, "seed": seed}, out_dir)
print("\nAll full-pool fine-tunes done")
