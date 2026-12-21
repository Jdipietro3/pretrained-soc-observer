# Fine-tunes for the outside-review controls, at 1/2/4/8 files x 5 seeds on both cells (05's draws):
#   pretrained_large_s1, _s2, pretrained_centered: 04g's backbones with 05's recipe (500 steps, 1e-4);
#   pretrained_gru_head_lr1e4, pretrained_small_tf_lr1e4: 04f's small backbones fine-tuned at the big
#     model's 1e-4 instead of 05j's 3e-4, so a gap between small and big pretrained models can't be
#     put down to the learning rate alone.
# Post hoc on Panasonic. 09 and 13 score them.
# Run from the repo root after 04f and 04g: python scripts/05k_finetune_controls.py
# Safe to stop and rerun: every run checkpoints, finished runs are skipped, and several copies
# can run at once (train.claim).
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, RawTokens, SocFilter

OUT = Path("results/05k_finetune_controls")
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
          "lambda_correction": 0.01, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500, "ckpt_every": 100}
big = lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False)
methods = [("pretrained_large_s1", big, "results/04g_pretrain_controls/large_s1/backbone.pt"),
           ("pretrained_large_s2", big, "results/04g_pretrain_controls/large_s2/backbone.pt"),
           ("pretrained_centered", big, "results/04g_pretrain_controls/centered/backbone.pt"),
           ("pretrained_gru_head_lr1e4", lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False),
            "results/04f_pretrain_small/gru_head/backbone.pt"),
           ("pretrained_small_tf_lr1e4", lambda: SocFilter(Encoder(32, 1, 2), 32, 0.002, "gru", False),
            "results/04f_pretrain_small/small_tf/backbone.pt")]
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
            for name, build, backbone in methods:
                if not Path(backbone).exists():
                    continue  # still pretraining
                out_dir = OUT / cell / f"n{n_files}_seed{seed}_{name}"
                ckpt = out_dir / "checkpoint.pt"
                if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == config["steps"]:
                    continue
                print(f"\n{cell}, {name}, {n_files} files, seed {seed}")
                torch.manual_seed(seed)
                model = build().to(device)
                model.load_state_dict(torch.load(backbone, map_location=device))
                train.train(model, train.with_circuit(files, train.hg2_circuits(files)), sim_val,
                            {**config, "seed": seed}, out_dir)
print("\nAll control fine-tunes done")
