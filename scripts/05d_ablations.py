# Which part of the model does the work? Added after scratch on all 48 HG2 files (05b) beat
# every EKF: is that the transformer, the network at all, or the observer structure (coulomb
# counting plus a correction from the OCV residual, fed back every step)?
# Each variant changes one thing and trains from scratch, so pretraining can't muddy it:
#   linear: no network. Token means plus the head's features straight into one linear layer,
#     a learned observer gain on the OCV residual with a resistance term (7 parameters);
#   no_encoder: the transformer removed; the GRU head sees each token's 30 raw values;
#   gru_encoder: a 2-layer GRU (d 256, about the transformer's size) in place of attention;
#   open_loop: the full model, but the correction never feeds back (the plan's absolute head):
#     coulomb counting from the start plus a bounded offset, like boosting.
# The 33k-parameter small model (05b) is the fifth check, on model size.
# 8 and all pool files, 3 seeds, 05's draws and 1500 steps. Learning rates: 05's
# 3e-4 for the two full-size variants, 05b's small-model 1e-3 for no_encoder, and 1e-2 for
# linear, whose weights start at zero and need to reach order one in 1500 steps.
# HG2's test set has been seen many times, so this is exploratory. Panasonic was added on the MI300X
# droplet after its protocol was frozen, so its ablations are post hoc too.
# Saves checkpoints only; 09 scores them.
# Run from the repo root: python scripts/05d_ablations.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped.
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, GRUEncoder, RawTokens, SocFilter, TokenMeans

OUT = Path("results/05d_ablations")
device = "cuda" if torch.cuda.is_available() else "cpu"


def linear():
    return SocFilter(TokenMeans(), 3, 0.002, "linear", False)


def no_encoder():
    return SocFilter(RawTokens(), 3 * 10, 0.002, "gru", False)


def gru_encoder():
    return SocFilter(GRUEncoder(256, 2), 256, 0.002, "gru", False)


def open_loop():
    return SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False, feedback=False, eps_max=0.25)


shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
          "lambda_correction": 0.01, "steps": 1500, "warmup_steps": 150, "val_every": 1500, "ckpt_every": 100}
variants = [("linear", linear, 1e-2), ("no_encoder", no_encoder, 1e-3),
            ("gru_encoder", gru_encoder, 3e-4), ("open_loop", open_loop, 3e-4)]
seeds = [0, 1, 2]
cells = {"hg2": (data.hg2_drive_runs, data.is_test), "panasonic": (data.pana_drive_runs, data.pana_is_test)}

sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))
for name, make, lr in variants:
    print(f"{name}: {sum(p.numel() for p in make().parameters()):,} parameters")

for cell, (load, is_test) in cells.items():
    pool = [r for r in load() if not is_test(r)]
    for n_files in [8, len(pool)]:
        for seed in seeds:
            files = pool if n_files == len(pool) else [
                pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            for name, make, lr in variants:
                out_dir = OUT / cell / f"n{n_files}_seed{seed}_{name}"
                ckpt = out_dir / "checkpoint.pt"
                if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == shared["steps"]:
                    continue
                print(f"\n{cell}, {name}, {n_files} files, seed {seed}")
                torch.manual_seed(seed)
                model = make().to(device)
                train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                            {**shared, "lr": lr, "seed": seed}, out_dir)
print("\nAll ablations trained")
