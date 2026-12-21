# 05's HG2 fine-tunes run again, unchanged, on the MI300X. 04 and 05 trained on the laptop's
# RX 6700S, while 04b-05h trained on the droplet, so this measures how much hardware and its
# nondeterminism move the result: the same configs, seeds and file draws, only the GPU differs.
# If pretrained_mi300x and scratch_mi300x match 05's pretrained and scratch within seed noise,
# comparisons across the two machines are fair. 09 scores them.
# Run from the repo root: python scripts/05r_mi300x_repro.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped, and several copies
# can run at once (train.claim).
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/05r_mi300x_repro/hg2")
device = "cuda" if torch.cuda.is_available() else "cpu"

# 05's configs exactly
shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1,
          "lambda_voltage": 0.0, "lambda_correction": 0.01, "ckpt_every": 100}
kinds = {
    "pretrained": {**shared, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500},
    "scratch": {**shared, "steps": 1500, "lr": 3e-4, "warmup_steps": 150, "val_every": 1500},
}
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]

pool = [r for r in data.hg2_drive_runs() if not data.is_test(r)]
sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))

for n_files in n_files_list:
    for seed in seeds:
        files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
        for kind, cfg in kinds.items():
            out_dir = OUT / f"n{n_files}_seed{seed}_{kind}_mi300x"
            ckpt = out_dir / "checkpoint.pt"
            if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == cfg["steps"]:
                continue
            print(f"\n{kind}, {n_files} files, seed {seed}")
            torch.manual_seed(seed)
            model = SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False).to(device)
            if kind == "pretrained":
                model.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
            train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                        {**cfg, "seed": seed}, out_dir)
print("\nAll MI300X repeats done")
