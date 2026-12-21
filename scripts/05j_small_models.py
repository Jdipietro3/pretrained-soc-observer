# The small models through the whole pipeline, next to the same models from scratch, at 1/2/4/8
# files x 5 seeds on both cells (05's file draws):
#   pretrained_gru_head, pretrained_small_tf: 04f's backbones fine-tuned for 500 steps like 05, at
#     3e-4 (the small models' 1e-3 scaled down as 05 scaled 3e-4 down to 1e-4 for the big model);
#   scratch_gru_head: the GRU head alone from scratch, 1500 steps at 1e-3 as in 05d, which ran only
#     8 and all files. scratch_small (05b) is the small transformer's from-scratch curve.
# Exploratory on HG2, post hoc on Panasonic. 09 and 13 score them.
# Run from the repo root after 04f: python scripts/05j_small_models.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped, and several copies
# can run at once (train.claim).
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, RawTokens, SocFilter

OUT = Path("results/05j_small_models")
device = "cuda" if torch.cuda.is_available() else "cpu"

shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
          "lambda_correction": 0.01, "ckpt_every": 100}
finetune = {**shared, "steps": 500, "lr": 3e-4, "warmup_steps": 50, "val_every": 500}
scratch = {**shared, "steps": 1500, "lr": 1e-3, "warmup_steps": 150, "val_every": 1500}
gru_head = lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False)
small_tf = lambda: SocFilter(Encoder(32, 1, 2), 32, 0.002, "gru", False)
methods = [("scratch_gru_head", gru_head, None, scratch),
           ("pretrained_gru_head", gru_head, "results/04f_pretrain_small/gru_head/backbone.pt", finetune),
           ("pretrained_small_tf", small_tf, "results/04f_pretrain_small/small_tf/backbone.pt", finetune)]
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
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            for name, build, backbone, cfg in methods:
                if backbone and not Path(backbone).exists():
                    continue  # another worker may still be pretraining it
                out_dir = OUT / cell / f"n{n_files}_seed{seed}_{name}"
                ckpt = out_dir / "checkpoint.pt"
                if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == cfg["steps"]:
                    continue
                print(f"\n{cell}, {name}, {n_files} files, seed {seed}")
                torch.manual_seed(seed)
                model = build().to(device)
                if backbone:
                    model.load_state_dict(torch.load(backbone, map_location=device))
                train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                            {**cfg, "seed": seed}, out_dir)
print("\nAll small-model runs done")
