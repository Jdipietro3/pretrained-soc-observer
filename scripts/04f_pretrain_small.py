# Can a small model carry the pretrained-to-fine-tuned pipeline? From scratch with 8 or more
# files, the GRU head alone (05d's no_encoder, 19k parameters) and the small transformer (05b,
# 33k) match the 835k model, so the big model earns its cost only through pretraining. This
# pretrains both small models on 04c's 2000 simulated cells with 04c's schedule (6000 steps),
# at the small models' learning rate (1e-3, as in 05b and 05d). 05j fine-tunes them.
# Added on the MI300X droplet (December 19); exploratory on HG2, post hoc on Panasonic.
# Run from the repo root: python scripts/04f_pretrain_small.py
# Safe to stop and rerun: training resumes from its checkpoint. Several copies can run at once.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, RawTokens, SocFilter

OUT = Path("results/04f_pretrain_small")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"steps": 6000, "batch_size": 128, "lr": 1e-3, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100, "seed": 0}
builds = {"gru_head": lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False),
          "small_tf": lambda: SocFilter(Encoder(32, 1, 2), 32, 0.002, "gru", False)}

runs, _ = data.load_sim_cells("data/sim/large")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_batch = train.make_batch([r for r in runs if data.is_sim_test(r)], 512, np.random.default_rng(1234))

for name, build in builds.items():
    if (OUT / name / "backbone.pt").exists():
        continue
    print(f"\n{name}: {sum(p.numel() for p in build().parameters()):,} parameters, {len(train_runs)} training runs")
    torch.manual_seed(config["seed"])
    model = build().to(device)
    if train.train(model, train_runs, val_batch, config, OUT / name / "backbone") is not None:
        torch.save(model.state_dict(), OUT / name / "backbone.pt")

rows = []
for name, path, build in [("04c (835k)", "results/04c_pretrain_large/backbone.pt",
                           lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False))] + \
                         [(n, OUT / n / "backbone.pt", b) for n, b in builds.items()]:
    if not Path(path).exists():
        continue
    model = build().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    r = train.evaluate_windows(model, val_batch, device)
    rows.append({"backbone": name, "val_rmse": r["val_rmse"] * 100, "val_rmse_settled": r["val_rmse_settled"] * 100})
table = pd.DataFrame(rows)
table.to_csv(OUT / "held_out_sim.csv", index=False)
print("\nHeld-out simulated cells (%):")
print(table.round(2).to_string(index=False))
