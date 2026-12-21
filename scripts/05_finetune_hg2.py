# The main result: fine-tune on 1, 2, 4 and 8 real HG2 drive files, pretrained backbone
# against the same model trained from scratch on the same files, with the EKF's circuit
# fit on those same files too. Each seed draws its own files from the 48-file pool.
# Scored on the 16 held-out test files, corrupted inputs, starts at 0 and ±20%.
# Run from the repo root: python scripts/05_finetune_hg2.py
# Safe to stop and rerun: each fine-tune checkpoints, and the CSV is rewritten after every
# trial, so finished trials are skipped.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/05_finetune_hg2")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

model_config = {"d_model": 128, "n_layers": 4, "n_heads": 4, "delta_max_per_s": 0.002,
                "head_kind": "gru", "circuit_features": False}
shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1,
          "lambda_voltage": 0.0, "lambda_correction": 0.01, "ckpt_every": 100}
# The pretrained model starts close, so it gets a short, gentle fine-tune. From scratch
# needs far more steps to get anywhere; giving it the same 500 would be unfair to it.
kinds = {
    "pretrained": {**shared, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500},
    "scratch": {**shared, "steps": 1500, "lr": 3e-4, "warmup_steps": 150, "val_every": 1500},
}
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}

# ---------------------------------------------------------------- data

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
test = [r for r in hg2 if data.is_test(r)]
# train() logs validation; a small fixed set of held-out simulated windows shows whether
# fine-tuning forgets the simulator. Real test files are never used to steer training.
sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))
print(f"{len(pool)} pool files, {len(test)} test files")

# ---------------------------------------------------------------- learning curve

results_path = OUT / "results.csv"
results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
done = set() if results.empty else set(zip(results.n_files, results.seed, results.method))

for n_files in n_files_list:
    for seed in seeds:
        files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
        names = ", ".join(f["name"] for f in files)
        circuit_at = train.hg2_circuits(files)
        finetune_runs = train.with_circuit(files, circuit_at)
        todo = [k for k in kinds if (n_files, seed, k) not in done]
        if not todo:
            continue
        print(f"\n{n_files} files, seed {seed}: {names}")
        models = {}
        for kind in todo:
            torch.manual_seed(seed)
            model = SocFilter(Encoder(model_config["d_model"], model_config["n_layers"], model_config["n_heads"]),
                              model_config["d_model"], model_config["delta_max_per_s"], model_config["head_kind"],
                              model_config["circuit_features"]).to(device)
            if kind == "pretrained":
                model.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
            train.train(model, finetune_runs, sim_val, {**kinds[kind], "seed": seed},
                        OUT / f"n{n_files}_seed{seed}_{kind}")
            models[kind] = model
        res = train.evaluate_hg2(models, test, circuit_at, device, EKF_NOISE)
        # keep the EKF once per file draw; coulomb counting doesn't depend on the files at all
        keep = todo + ([] if (n_files, seed, "ekf") in done else ["ekf"])
        res = res[(res.condition == "corrupted") & res.method.isin(keep)]
        res = res.assign(n_files=n_files, seed=seed, files=names)
        results = pd.concat([results, res], ignore_index=True)
        results.to_csv(results_path, index=False)
        done |= {(n_files, seed, m) for m in res.method.unique()}
        line = res.groupby("method").agg(rmse=("rmse", "mean"), worst=("max_err_settled", "max")) * 100
        print("  " + "   ".join(f"{m}: RMSE {r.rmse:.2f}%, worst settled {r.worst:.1f}%" for m, r in line.iterrows()))

# ---------------------------------------------------------------- summary

print("\nMean RMSE over test files and starts (%), corrupted inputs; ± is the spread over seeds")
per_seed = results.groupby(["n_files", "method", "seed"]).rmse.mean().unstack("seed") * 100
print(pd.DataFrame({"mean": per_seed.mean(1), "seed sd": per_seed.std(1)}).round(2).unstack("method").to_string())
print("\nWorst error after 20 minutes, held-out 0 °C files (%)")
cold = results[results.ambient_c == 0]
print((cold.groupby(["n_files", "method"]).max_err_settled.max().unstack() * 100).round(1).to_string())
