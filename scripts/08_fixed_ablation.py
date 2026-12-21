# Ablation: does pretraining help because the simulated cells vary, or just because the model
# sees simulated data at all? Same as 04 and 05 in every way except the simulations: one fixed
# cell (02c) instead of 200 randomized ones, with identical load profiles and temperatures.
# Pretrain with 04's config, check it on the randomized held-out simulated cells and zero-shot
# on HG2, then fine-tune on 05's exact file draws with 05's pretrained settings.
# Run from the repo root: python scripts/08_fixed_ablation.py
# Safe to stop and rerun: training resumes from checkpoints, and finished trials are skipped.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/08_fixed_ablation")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

pretrain_config = {
    "d_model": 128, "n_layers": 4, "n_heads": 4, "delta_max_per_s": 0.002, "head_kind": "gru",
    "circuit_features": False, "steps": 6000, "batch_size": 128, "lr": 3e-4, "weight_decay": 0.01,
    "warmup_steps": 200, "ramp_frac": 0.2, "lambda_max": 0.1, "lambda_voltage": 0.0,
    "lambda_correction": 0.01, "val_every": 500, "ckpt_every": 100, "seed": 0,
}
finetune_config = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1,
                   "lambda_voltage": 0.0, "lambda_correction": 0.01, "ckpt_every": 100,
                   "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500}
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}


def new_model():
    c = pretrain_config
    return SocFilter(Encoder(c["d_model"], c["n_layers"], c["n_heads"]), c["d_model"], c["delta_max_per_s"],
                     c["head_kind"], c["circuit_features"]).to(device)


# ---------------------------------------------------------------- pretrain on the fixed cell

fixed_runs, _ = data.load_sim_cells("data/sim/fixed")
train.add_sim_ecm(fixed_runs)
train_runs = [r for r in fixed_runs if not data.is_sim_test(r)]
# Validation is 04's: the same 512 windows from the randomized held-out cells, so the two
# backbones are scored on identical simulated data
pilot_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(pilot_runs)
val_batch = train.make_batch([r for r in pilot_runs if data.is_sim_test(r)], 512, np.random.default_rng(1234))
print(f"{len(train_runs)} fixed-cell training runs")

torch.manual_seed(pretrain_config["seed"])
model = new_model()
train.train(model, train_runs, val_batch, pretrain_config, OUT / "backbone")
torch.save(model.state_dict(), OUT / "backbone.pt")

sim = pd.DataFrame([{"backbone": "fixed cell", **train.evaluate_windows(model, val_batch, device)}])
randomized = new_model()
randomized.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
sim = pd.concat([sim, pd.DataFrame([{"backbone": "randomized", **train.evaluate_windows(randomized, val_batch, device)}])])
sim.to_csv(OUT / "sim_check.csv", index=False)
print("\nHeld-out randomized simulated cells, corrupted, ±30% starts (%)")
print((sim.set_index("backbone").drop(columns="cc_rmse") * 100).round(2).to_string())

# ---------------------------------------------------------------- zero-shot on HG2

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
test = [r for r in hg2 if data.is_test(r)]
zero = train.evaluate_hg2({"fixed": model}, test, train.hg2_circuits(pool), device, EKF_NOISE)
zero.to_csv(OUT / "zero_shot_hg2.csv", index=False)
corr = zero[zero.condition == "corrupted"]
print("\nZero-shot on HG2 test files, corrupted, mean RMSE by start (%)")
print((corr.pivot_table(index="soc0_offset", columns="method", values="rmse") * 100).round(2).to_string())

# ---------------------------------------------------------------- fine-tune on 05's draws

sim_val = train.make_batch([r for r in pilot_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))
results_path = OUT / "results.csv"
results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
done = set() if results.empty else set(zip(results.n_files, results.seed))

for n_files in n_files_list:
    for seed in seeds:
        if (n_files, seed) in done:
            continue
        files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
        circuit_at = train.hg2_circuits(files)
        print(f"\n{n_files} files, seed {seed}: {', '.join(f['name'] for f in files)}")
        torch.manual_seed(seed)
        model = new_model()
        model.load_state_dict(torch.load(OUT / "backbone.pt", map_location=device))
        train.train(model, train.with_circuit(files, circuit_at), sim_val, {**finetune_config, "seed": seed},
                    OUT / f"n{n_files}_seed{seed}_pretrained_fixed")
        res = train.evaluate_hg2({"pretrained_fixed": model}, test, circuit_at, device, EKF_NOISE)
        res = res[(res.condition == "corrupted") & (res.method == "pretrained_fixed")]
        res = res.assign(n_files=n_files, seed=seed)
        results = pd.concat([results, res], ignore_index=True)
        results.to_csv(results_path, index=False)
        print(f"  pretrained_fixed: RMSE {res[res.soc0_offset == 0].rmse.mean() * 100:.2f}% (true start), "
              f"worst settled {res.max_err_settled.max() * 100:.1f}%")

# ---------------------------------------------------------------- summary

both = pd.concat([results, pd.read_csv("results/05_finetune_hg2/results.csv")])
both = both[both.soc0_offset == 0]
print("\nMean RMSE over test files, true start (%), corrupted inputs")
print((both.groupby(["n_files", "method"]).rmse.mean().unstack() * 100).round(2).to_string())
