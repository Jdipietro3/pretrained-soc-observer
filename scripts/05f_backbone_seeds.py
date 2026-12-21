# Fine-tune the two extra backbones (04b, pretraining seeds 1 and 2) exactly as 05 (HG2) and
# 11 (Panasonic) fine-tuned the first: 500 steps, lr 1e-4, the same file draws, 1/2/4/8 files
# × 5 seeds. With three backbones the spread due to pretraining itself can be measured.
# Saves checkpoints only; 09 and 13 score them as pretrained_bb1 and pretrained_bb2.
# Run from the repo root after 04b: python scripts/05f_backbone_seeds.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped, and several copies
# can run at once (train.claim).
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/05f_backbone_seeds")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
          "lambda_correction": 0.01, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500, "ckpt_every": 100}
backbone_seeds = [1, 2]
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]
cells = {"hg2": (data.hg2_drive_runs, data.is_test), "panasonic": (data.pana_drive_runs, data.pana_is_test)}

sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))

for cell, (load, is_test) in cells.items():
    pool = [r for r in load() if not is_test(r)]
    for bb in backbone_seeds:
        if not Path(f"results/04b_pretrain_seeds/seed{bb}/backbone.pt").exists():
            print(f"backbone {bb} not pretrained yet, skipped")  # another worker may still be on it
            continue
        for n_files in n_files_list:
            for seed in seeds:
                out_dir = OUT / cell / f"n{n_files}_seed{seed}_pretrained_bb{bb}"
                ckpt = out_dir / "checkpoint.pt"
                if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == config["steps"]:
                    continue
                files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
                print(f"\n{cell}, backbone {bb}, {n_files} files, seed {seed}")
                torch.manual_seed(seed)
                model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
                model.load_state_dict(torch.load(f"results/04b_pretrain_seeds/seed{bb}/backbone.pt", map_location=device))
                train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                            {**config, "seed": seed}, out_dir)
print("\nAll extra-backbone fine-tunes done")
