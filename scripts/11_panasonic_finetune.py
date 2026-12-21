# Second cell, part 1: EKF noise tuning and fine-tuning on the Panasonic 18650PF pool, exactly
# as frozen in panasonic-preregistration.md. Nothing here touches the test files; 13 scores
# everything at once.
#   EKF noise: 01's grid search, on corrupted pool runs of UDDS and Cycle_1 from ±20% starts,
#   with circuits fit on the pool. Saved to ekf_noise.json.
#   Fine-tuning: 05's settings, pretrained (04's backbone) and scratch, 1/2/4/8 files × 5 seeds.
# Run from the repo root: python scripts/11_panasonic_finetune.py
# Safe to stop and rerun: the tuning CSV is resumed, and every fine-tune checkpoints.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/11_panasonic")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

model_config = {"d_model": 128, "n_layers": 4, "n_heads": 4, "delta_max_per_s": 0.002,
                "head_kind": "gru", "circuit_features": False}
shared = {"batch_size": 128, "weight_decay": 0.01, "ramp_frac": 0.2, "lambda_max": 0.1,
          "lambda_voltage": 0.0, "lambda_correction": 0.01, "ckpt_every": 100}
kinds = {
    "pretrained": {**shared, "steps": 500, "lr": 1e-4, "warmup_steps": 50, "val_every": 500},
    "scratch": {**shared, "steps": 1500, "lr": 3e-4, "warmup_steps": 150, "val_every": 1500},
}
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]
tuning_config = {
    "tuning_profiles": ["UDDS", "Cycle_1"],
    "tuning_offsets": [-0.2, 0.2],
    "q_soc": [1e-10, 1e-8, 1e-6, 1e-5, 1e-4],
    "q_bias": [0.0, 1e-10, 1e-8],
    # 01's grid, widened before any test scoring: on this cell the best sat at its edges
    # (r_v 10, q_soc 1e-6); see Deviations in panasonic-preregistration.md
    "r_v": [1e-3, 1e-2, 1e-1, 1.0, 10.0, 30.0, 100.0],
}

# ---------------------------------------------------------------- data

runs = data.pana_drive_runs()
pool = [r for r in runs if not data.pana_is_test(r)]
print(f"{len(pool)} pool files, {len(runs) - len(pool)} test files (not loaded into anything here)")
sim_runs, _ = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(sim_runs)
sim_val = train.make_batch([r for r in sim_runs if data.is_sim_test(r)], 128, np.random.default_rng(1234))

# ---------------------------------------------------------------- EKF noise, on pool files only

noise_path = OUT / "ekf_noise.json"
if not noise_path.exists():
    circuit_at = train.hg2_circuits(pool)
    tune_runs = []
    for r in pool:
        if r["profile"] in tuning_config["tuning_profiles"]:
            start = int(np.argmax(r["soc"] <= 0.8))
            w = {**r, **{k: r[k][start:] for k in ["t", "V", "I", "T", "soc"]}}
            tune_runs.append(data.corrupt_inputs(w, data.test_rng(w)))
    print(f"Tuning EKF noise on {len(tune_runs)} corrupted pool runs")
    tuning_path = OUT / "ekf_tuning.csv"
    tuning = pd.read_csv(tuning_path).to_dict("records") if tuning_path.exists() else []
    done = {(t["q_soc"], t["q_bias"], t["r_v"]) for t in tuning}
    for q_soc in tuning_config["q_soc"]:
        for q_bias in tuning_config["q_bias"]:
            for r_v in tuning_config["r_v"]:
                if (q_soc, q_bias, r_v) in done:
                    continue
                rmses = []
                for run in tune_runs:
                    for off in tuning_config["tuning_offsets"]:
                        soc0 = float(np.clip(run["soc"][0] + off, 0, 1))
                        est = ecm.run_ekf(run, soc0, circuit_at(run["ambient_c"]), q_soc, q_bias, r_v)
                        rmses.append(soc_metrics(est, run["soc"])["rmse"])
                tuning.append({"q_soc": q_soc, "q_bias": q_bias, "r_v": r_v, "rmse": float(np.mean(rmses))})
                pd.DataFrame(tuning).to_csv(tuning_path, index=False)
                print(f"  q_soc {q_soc:.0e}  q_bias {q_bias:.0e}  r_v {r_v:.0e}  RMSE {np.mean(rmses) * 100:5.2f}%")
    best = min(tuning, key=lambda t: t["rmse"])
    noise_path.write_text(json.dumps({k: best[k] for k in ["q_soc", "q_bias", "r_v"]}))
print("EKF noise:", json.loads(noise_path.read_text()))

# ---------------------------------------------------------------- fine-tune

for n_files in n_files_list:
    for seed in seeds:
        files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
        finetune_runs = train.with_circuit(files, train.hg2_circuits(files))
        for kind, cfg in kinds.items():
            out_dir = OUT / f"n{n_files}_seed{seed}_{kind}"
            ckpt = out_dir / "checkpoint.pt"
            if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["step"] == cfg["steps"]:
                continue
            print(f"\n{n_files} files, seed {seed}, {kind}: {', '.join(f['name'] for f in files)}")
            torch.manual_seed(seed)
            model = SocFilter(Encoder(model_config["d_model"], model_config["n_layers"], model_config["n_heads"]),
                              model_config["d_model"], model_config["delta_max_per_s"], model_config["head_kind"],
                              model_config["circuit_features"]).to(device)
            if kind == "pretrained":
                model.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
            train.train(model, finetune_runs, sim_val, {**cfg, "seed": seed}, out_dir)
print("\nAll fine-tunes done")
