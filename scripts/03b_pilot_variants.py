# Why is the pilot learning curve flat? 03 showed 99 to 745 training runs all land at
# 3.1 to 3.3% settled RMSE, behind the EKF on the same windows (2.77%). Two suspects:
# the 0.05%/s correction cap (a 30% start takes 10 minutes to remove), and a head with no
# memory, which can't tell a long-biased voltage residual from a real SoC error. A third
# question came out of the same diagnosis: the worst windows follow a badly fitted circuit
# model, so does the model do better without the hand-fitted circuit features at all?
# Each variant trains on all 180 pilot training cells.
# Run from the repo root: python scripts/03b_pilot_variants.py
# Safe to stop and rerun: each variant checkpoints, and finished variants are skipped.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/03b_pilot_variants")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

base = {
    "d_model": 128,
    "n_layers": 4,
    "n_heads": 4,
    "delta_max_per_s": 0.0005,
    "head_kind": "mlp",
    "circuit_features": True,
    "steps": 2000,
    "batch_size": 128,
    "lr": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 200,
    "ramp_frac": 0.2,
    "lambda_max": 0.1,
    "lambda_voltage": 0.1,
    "lambda_correction": 0.01,
    "val_every": 250,
    "ckpt_every": 100,
    "seed": 0,
}
variants = {
    "cap_0.05_mlp": {**base},
    "cap_0.2_mlp": {**base, "delta_max_per_s": 0.002},
    "cap_0.05_gru": {**base, "head_kind": "gru"},
    "cap_0.2_gru": {**base, "delta_max_per_s": 0.002, "head_kind": "gru"},
    # raw V minus OCV only; the voltage loss is off too, since without the circuit it would
    # penalize the ordinary resistive drop
    "cap_0.2_gru_no_circuit": {**base, "delta_max_per_s": 0.002, "head_kind": "gru",
                               "circuit_features": False, "lambda_voltage": 0.0},
}

# ---------------------------------------------------------------- data, same windows as 03

runs, cells = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_runs = [r for r in runs if data.is_sim_test(r)]
val_batch = train.make_batch(val_runs, 512, np.random.default_rng(1234))
print(f"{len(train_runs)} training runs, {len(val_runs)} validation runs, 512 fixed validation windows")

# ---------------------------------------------------------------- EKF on the same windows

# rebuild which run each window came from, by replaying the batch's random draws
rng = np.random.default_rng(1234)
window_runs = []
for i in range(512):
    state = rng.bit_generator.state
    window_runs.append(val_runs[int(rng.integers(len(val_runs)))])
    rng.bit_generator.state = state
    train.make_batch(val_runs, 1, rng)

truth = val_batch["soc_true"][:, train.START_S:].numpy()
mask = val_batch["mask"][:, train.START_S:].numpy()
ekf = np.zeros_like(truth)
for i, r in enumerate(window_runs):
    n = int(mask[i].sum()) + train.START_S
    x = val_batch["x"][i, train.START_S - 1:n].numpy()
    c_rate = x[:, 1] * 2  # the corrupted current over the corrupted capacity, as the model sees it
    w = {"V": x[:, 0] * 0.4 + 3.6, "I": c_rate * r["q_nom"], "q_nom": r["q_nom"], "ocv_v": r["ocv_v"]}
    ekf[i, :n - train.START_S] = ecm.run_ekf(w, float(val_batch["soc0"][i]), r["ecm"], 1e-10, 0.0, 1.0)[1:]
err = (ekf - truth) * mask
late = slice(err.shape[1] // 3, None)
ekf_row = {"variant": "EKF (HG2 tuning)",
           "val_rmse": np.sqrt((err ** 2).sum() / mask.sum()),
           "val_rmse_settled": np.sqrt((err[:, late] ** 2).sum() / mask[:, late].sum()),
           "val_max_settled": np.abs(err[:, late]).max()}
print(f"EKF: RMSE {ekf_row['val_rmse'] * 100:.2f}%  settled {ekf_row['val_rmse_settled'] * 100:.2f}%"
      f"  worst settled {ekf_row['val_max_settled'] * 100:.1f}%")

# ---------------------------------------------------------------- variants

results_path = OUT / "results.csv"
results = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []
done = {r["variant"] for r in results}

for name, config in variants.items():
    if name in done:
        print(f"\n{name}: already done")
        continue
    print(f"\n{name}")
    torch.manual_seed(config["seed"])
    model = SocFilter(Encoder(config["d_model"], config["n_layers"], config["n_heads"]),
                      config["d_model"], config["delta_max_per_s"], config["head_kind"],
                      config["circuit_features"]).to(device)
    log = train.train(model, train_runs, val_batch, config, OUT / name)
    final = log.iloc[-1]
    results.append({"variant": name, "val_rmse": final.val_rmse, "val_rmse_settled": final.val_rmse_settled,
                    "val_max_settled": final.val_max_settled, "best_val_rmse": log.val_rmse.min()})
    pd.DataFrame(results).to_csv(results_path, index=False)

# ---------------------------------------------------------------- summary

table = pd.DataFrame(results + [ekf_row])
for c in ["val_rmse", "val_rmse_settled", "val_max_settled", "best_val_rmse"]:
    table[c] = (table[c] * 100).round(2)
print("\nHeld-out simulated cells, corrupted inputs, ±30% starts (%)")
print(table.to_string(index=False))
