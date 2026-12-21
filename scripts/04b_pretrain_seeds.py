# Two more pretraining runs, identical to 04 except the seed (1 and 2). Every fine-tune so far
# starts from one backbone, so the headline could rest on one lucky (or unlucky) pretraining
# run; both outside reviews flagged it. 05f fine-tunes each new backbone exactly as 05 and 11
# did, on both cells. Run on the MI300X droplet (December 18), where it costs minutes.
# Run from the repo root: python scripts/04b_pretrain_seeds.py
# Safe to stop and rerun: training resumes from its checkpoint. Several copies can run at
# once (train.claim), each taking a different seed.
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/04b_pretrain_seeds")
device = "cuda" if torch.cuda.is_available() else "cpu"

# 04's config, seed aside
config = {"steps": 6000, "batch_size": 128, "lr": 3e-4, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100}
seeds = [1, 2]

runs, cells = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_batch = train.make_batch([r for r in runs if data.is_sim_test(r)], 512, np.random.default_rng(1234))

for seed in seeds:
    out_dir = OUT / f"seed{seed}"
    if (out_dir / "backbone.pt").exists():
        continue
    print(f"\npretraining, seed {seed}")
    torch.manual_seed(seed)
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    if train.train(model, train_runs, val_batch, {**config, "seed": seed}, out_dir / "backbone") is not None:
        torch.save(model.state_dict(), out_dir / "backbone.pt")  # final weights, as in 04
print("\nAll extra backbones pretrained")
