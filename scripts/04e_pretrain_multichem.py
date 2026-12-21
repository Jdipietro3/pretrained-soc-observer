# Backbones pretrained on several chemistries instead of one, to test whether one base can serve
# different cells. Same config, seed and number of cells (2000) as 04c's NMC811-only backbone:
#   multichem: all six chemistries of 02f, 334 cells each, NCA included;
#   multichem_no_nca: five chemistries, 400 cells each, NCA left out. Panasonic's 18650PF is NCA
#     and HG2 is NMC, so the pair separates "more variety" from "the target chemistry was seen".
# Each backbone is also scored on held-out cells of every chemistry, next to 04 and 04c. 05i
# fine-tunes them. Added on the MI300X droplet (December 19); post hoc on Panasonic.
# Run from the repo root after 02f: python scripts/04e_pretrain_multichem.py
# Safe to stop and rerun: training resumes from its checkpoint. Several copies can run at once.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/04e_pretrain_multichem")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"steps": 6000, "batch_size": 128, "lr": 3e-4, "weight_decay": 0.01, "warmup_steps": 200,
          "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0, "lambda_correction": 0.01,
          "val_every": 500, "ckpt_every": 100, "seed": 0}
backbones = {"multichem": (["NMC811", "NMC532", "NMC (Kokam)", "NCA", "LCO", "LFP"], 334),
             "multichem_no_nca": (["NMC811", "NMC532", "NMC (Kokam)", "LCO", "LFP"], 400)}

runs, _ = data.load_sim_cells("data/sim/multichem")
for r in runs:
    r.setdefault("chemistry", "NMC811")  # 02d's cells predate the field
train.add_sim_ecm(runs)
# the same held-out NMC811 windows as 04c and 04d, so the training logs compare directly
large, _ = data.load_sim_cells("data/sim/large")
train.add_sim_ecm(large)
val_batch = train.make_batch([r for r in large if data.is_sim_test(r)], 512, np.random.default_rng(1234))

for name, (chems, per_chem) in backbones.items():
    out_dir = OUT / name
    if (out_dir / "backbone.pt").exists():
        continue
    train_runs = [r for r in runs if r["chemistry"] in chems and r["cell_id"] % 100000 < per_chem
                  and not data.is_sim_test(r)]
    print(f"\n{name}: {len(train_runs)} training runs, {len(chems)} chemistries x {per_chem} cells")
    torch.manual_seed(config["seed"])
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    if train.train(model, train_runs, val_batch, config, out_dir / "backbone") is not None:
        torch.save(model.state_dict(), out_dir / "backbone.pt")

# every backbone on held-out cells of each chemistry
chem_val = {c: train.make_batch([r for r in runs if r["chemistry"] == c and data.is_sim_test(r)], 256,
                                np.random.default_rng(1234))
            for c in ["NMC811", "NMC532", "NMC (Kokam)", "NCA", "LCO", "LFP"]}
rows = []
for name, path in [("04 (NMC811, 200 cells)", "results/04_pretrain/backbone.pt"),
                   ("04c (NMC811, 2000 cells)", "results/04c_pretrain_large/backbone.pt")] + \
                  [(n, OUT / n / "backbone.pt") for n in backbones]:
    if not Path(path).exists():
        continue
    model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    for chem, batch in chem_val.items():
        r = train.evaluate_windows(model, batch, device)
        rows.append({"backbone": name, "chemistry": chem, "val_rmse_settled": r["val_rmse_settled"] * 100})
table = pd.DataFrame(rows).pivot(index="backbone", columns="chemistry", values="val_rmse_settled")
table.to_csv(OUT / "held_out_by_chemistry.csv")
print("\nHeld-out simulated cells by chemistry, RMSE after 20 minutes (%):")
print(table.round(2).to_string())
