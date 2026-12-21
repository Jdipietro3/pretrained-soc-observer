# A backbone pretrained on ten times the simulated cells (02d: 2000 cells, 10,000 runs, which
# contain the pilot's 200) with 04's config and seed unchanged, so the only difference from
# 04's backbone is the amount and variety of simulated data. 05g fine-tunes it as 05 and 11
# fine-tuned 04's. Added on the MI300X droplet (December 18), after the Panasonic protocol
# was frozen, so its Panasonic results are post hoc.
# Run from the repo root after 02d: python scripts/04c_pretrain_large.py
# Safe to stop and rerun: training resumes from its checkpoint.
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/04c_pretrain_large")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"steps": 6000, "batch_size": 128, "lr": 3e-4, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100, "seed": 0}

runs, cells = data.load_sim_cells("data/sim/large")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_runs = [r for r in runs if data.is_sim_test(r)]
val_batch = train.make_batch(val_runs, 512, np.random.default_rng(1234))
print(f"{len(train_runs)} training runs, {len(val_runs)} validation runs")

if not (OUT / "backbone.pt").exists():
    torch.manual_seed(config["seed"])
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    if train.train(model, train_runs, val_batch, config, OUT / "backbone") is not None:
        torch.save(model.state_dict(), OUT / "backbone.pt")
# 04's backbone on the same held-out large-set windows, for comparison
small = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
small.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
large = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
large.load_state_dict(torch.load(OUT / "backbone.pt", map_location=device))
for name, m in [("04 backbone (pilot, 1000 runs)", small), ("04c backbone (10,000 runs)", large)]:
    r = train.evaluate_windows(m, val_batch, device)
    print(f"{name}: held-out simulated cells RMSE {r['val_rmse'] * 100:.2f}%, settled {r['val_rmse_settled'] * 100:.2f}%")
