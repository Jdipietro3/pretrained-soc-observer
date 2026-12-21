# Fine-tune only the head: the pretrained transformer stays frozen and only the GRU head and
# output layer (37k of 835k weights) learn from the real files. Two reasons to try it:
#   with one or two files a full fine-tune can drift from what pretraining learned (weight
#   decay pulls towards zero, not towards the pretrained weights), and a frozen encoder can't;
#   one shared backbone with a small head per cell is easier to deploy than a model per cell.
# 05's recipe exactly (500 steps, lr 1e-4, same file draws, 5 seeds); the only change is what's
# frozen, so the comparison with 05's and 11's full fine-tunes is clean. Exploratory on HG2; Panasonic
# was added on the MI300X droplet after its protocol was frozen, so post hoc there.
# Saves checkpoints only; 09 scores them.
# Run from the repo root: python scripts/05e_head_only.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped.
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/05e_head_only")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
          "lambda_correction": 0.01, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500, "ckpt_every": 100}
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]

cells = {"hg2": (data.hg2_drive_runs, data.is_test), "panasonic": (data.pana_drive_runs, data.pana_is_test)}
sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))

for cell, (load, is_test) in cells.items():
    pool = [r for r in load() if not is_test(r)]
    for n_files in n_files_list:
        for seed in seeds:
            out_dir = OUT / cell / f"n{n_files}_seed{seed}_pretrained_head"
            ckpt = out_dir / "checkpoint.pt"
            if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == config["steps"]:
                continue
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            print(f"\n{cell}, head only, {n_files} files, seed {seed}: {', '.join(f['name'] for f in files)}")
            torch.manual_seed(seed)
            model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
            model.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
            # frozen weights get no gradient, so AdamW skips them (no update, no weight decay)
            for p in model.encoder.parameters():
                p.requires_grad = False
            train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                        {**config, "seed": seed}, out_dir)
print("\nAll head-only fine-tunes done")
