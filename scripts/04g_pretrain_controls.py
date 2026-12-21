# Controls from outside review (Gemini Helium and 4 Hydrogen, December 19), 04c's config throughout:
#   large_s1, large_s2: 04c's 2000 cells with pretraining seeds 1 and 2. 04c was one seed, and the
#     200-cell backbones (04, 04b) differ by up to 1.9 points on Panasonic at 1 file, so a 10x-data
#     claim has to rest on three seeds against three;
#   centered: 02g's 2000 NMC811 cells with multipliers centred on 1, the same prior as 04e's
#     multi-chemistry cells, so 04e can be compared with a single-chemistry backbone that differs
#     only in variety.
# 05k fine-tunes them. Run from the repo root after 02g: python scripts/04g_pretrain_controls.py
# Safe to stop and rerun: training resumes from its checkpoint. Several copies can run at once.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/04g_pretrain_controls")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"steps": 6000, "batch_size": 128, "lr": 3e-4, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100}
backbones = {"large_s1": ("data/sim/large", 1), "large_s2": ("data/sim/large", 2), "centered": ("data/sim/centered", 0)}

large, _ = data.load_sim_cells("data/sim/large")
train.add_sim_ecm(large)
val_batch = train.make_batch([r for r in large if data.is_sim_test(r)], 512, np.random.default_rng(1234))
loaded = {"data/sim/large": large}

for name, (folder, seed) in backbones.items():
    if (OUT / name / "backbone.pt").exists():
        continue
    if folder == "data/sim/centered" and len(list(Path(folder).glob("cell_*.npz"))) < 2000:
        print(f"{name}: 02g's simulations not finished yet, skipped")
        continue
    if folder not in loaded:
        loaded[folder], _ = data.load_sim_cells(folder)
        train.add_sim_ecm(loaded[folder])
    train_runs = [r for r in loaded[folder] if not data.is_sim_test(r)]
    print(f"\n{name}: {len(train_runs)} training runs from {folder}, seed {seed}")
    torch.manual_seed(seed)
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    if train.train(model, train_runs, val_batch, {**config, "seed": seed}, OUT / name / "backbone") is not None:
        torch.save(model.state_dict(), OUT / name / "backbone.pt")

rows = []
for name, path in [("04c", "results/04c_pretrain_large/backbone.pt")] + [(n, OUT / n / "backbone.pt") for n in backbones]:
    if not Path(path).exists():
        continue
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    r = train.evaluate_windows(model, val_batch, device)
    rows.append({"backbone": name, "val_rmse": r["val_rmse"] * 100, "val_rmse_settled": r["val_rmse_settled"] * 100})
table = pd.DataFrame(rows)
table.to_csv(OUT / "held_out_sim.csv", index=False)
print("\nHeld-out simulated NMC811 cells (shifted prior, 04c's windows) (%):")
print(table.round(2).to_string(index=False))
