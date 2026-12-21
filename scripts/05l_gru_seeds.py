# 04h's two extra GRU-head backbones fine-tuned exactly as 05j fine-tuned the first (500 steps at
# 3e-4, 1/2/4/8 files x 5 seeds, 05's file draws), on both cells. With 05j's runs this gives the
# pretrained GRU head three pretraining seeds. Post hoc on both cells. 09 and 13 score them as
# pretrained_gru_head_s1, _s2 and _s0r.
# Run from the repo root after 04h: python scripts/05l_gru_seeds.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped, and several copies
# can run at once (train.claim).
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import RawTokens, SocFilter

OUT = Path("results/05l_gru_seeds")
device = "cuda" if torch.cuda.is_available() else "cpu"

finetune = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
            "lambda_correction": 0.01, "ckpt_every": 100, "steps": 500, "lr": 3e-4, "warmup_steps": 50, "val_every": 500}
gru_head = lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False)
# s0r: 04f's seed rerun on the laptop's rebuilt simulated set, a check on how far the rebuild and
# the GPU move results, not a third independent seed
backbones = {f"pretrained_gru_head_s{bb}": f"results/04h_pretrain_gru_seeds/seed{bb}/backbone.pt" for bb in [1, 2]}
backbones["pretrained_gru_head_s0r"] = "results/04h_pretrain_gru_seeds/seed0/backbone.pt"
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
            for name, backbone in backbones.items():
                if not Path(backbone).exists():
                    continue
                out_dir = OUT / cell / f"n{n_files}_seed{seed}_{name}"
                ckpt = out_dir / "checkpoint.pt"
                if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == finetune["steps"]:
                    continue
                print(f"\n{cell}, {name}, {n_files} files, seed {seed}")
                torch.manual_seed(seed)
                model = gru_head().to(device)
                model.load_state_dict(torch.load(backbone, map_location=device))
                train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                            {**finetune, "seed": seed}, out_dir)
print("\nAll GRU-head seed runs done")
