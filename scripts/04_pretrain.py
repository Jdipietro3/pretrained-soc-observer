# Pretrain the backbone on all pilot training cells, then the two checks that need no
# real training data: does it beat the EKF on held-out simulated cells (experiment 1), and
# how does it do on HG2 with no fine-tuning at all (experiment 2, zero-shot)?
# The setup comes from 03b: a 0.2%/s cap, a GRU head, and no hand-fitted circuit features
# or voltage loss (all three beat the alternatives on held-out simulated cells).
# Run from the repo root: python scripts/04_pretrain.py
# Safe to stop and rerun: training resumes from its checkpoint; the evaluations (a few
# minutes) just run again.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/04_pretrain")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

config = {
    "d_model": 128,
    "n_layers": 4,
    "n_heads": 4,
    "delta_max_per_s": 0.002,
    "head_kind": "gru",
    "circuit_features": False,
    "steps": 6000,
    "batch_size": 128,
    "lr": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 200,
    "ramp_frac": 0.2,
    "lambda_max": 0.1,
    "lambda_voltage": 0.0,
    "lambda_correction": 0.01,
    "val_every": 500,
    "ckpt_every": 100,
    "seed": 0,
}
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}  # tuned on HG2 pool files in 01

# ---------------------------------------------------------------- pretrain

runs, cells = data.load_sim_cells("data/sim/pilot")
train.add_sim_ecm(runs)
train_runs = [r for r in runs if not data.is_sim_test(r)]
val_runs = [r for r in runs if data.is_sim_test(r)]
val_batch = train.make_batch(val_runs, 512, np.random.default_rng(1234))
print(f"{len(train_runs)} training runs, {len(val_runs)} validation runs")

torch.manual_seed(config["seed"])
model = SocFilter(Encoder(config["d_model"], config["n_layers"], config["n_heads"]), config["d_model"],
                  config["delta_max_per_s"], config["head_kind"], config["circuit_features"]).to(device)
train.train(model, train_runs, val_batch, config, OUT / "backbone")
torch.save(model.state_dict(), OUT / "backbone.pt")  # the final weights, which fine-tuning starts from

# ---------------------------------------------------------------- experiment 1: simulation check

# The EKF on the same 512 windows, rebuilt by replaying the batch's random draws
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
    w = {"V": x[:, 0] * 0.4 + 3.6, "I": x[:, 1] * 2 * r["q_nom"], "q_nom": r["q_nom"], "ocv_v": r["ocv_v"]}
    ekf[i, :n - train.START_S] = ecm.run_ekf(w, float(val_batch["soc0"][i]), r["ecm"], **EKF_NOISE)[1:]
err = (ekf - truth) * mask
late = slice(err.shape[1] // 3, None)
sim_rows = [{"method": "pretrained", **train.evaluate_windows(model, val_batch, device)},
            {"method": "ekf", "val_rmse": np.sqrt((err ** 2).sum() / mask.sum()),
             "val_rmse_settled": np.sqrt((err[:, late] ** 2).sum() / mask[:, late].sum()),
             "val_max_settled": np.abs(err[:, late]).max()}]
sim = pd.DataFrame(sim_rows).drop(columns="cc_rmse")
sim.to_csv(OUT / "sim_check.csv", index=False)
print("\nExperiment 1: held-out simulated cells, corrupted, ±30% starts (%)")
print((sim.set_index("method") * 100).round(2).to_string())

# ---------------------------------------------------------------- experiment 2: zero-shot on HG2

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
test = [r for r in hg2 if data.is_test(r)]
# the model and the EKF both get circuits fit on the whole pool, like experiment 0
results = train.evaluate_hg2({"pretrained": model}, test, train.hg2_circuits(pool), device, EKF_NOISE)
results.to_csv(OUT / "zero_shot_hg2.csv", index=False)

corr = results[results.condition == "corrupted"]
print("\nExperiment 2: HG2 test files, corrupted inputs, no fine-tuning (%)")
summary = corr.groupby(["method", corr.soc0_offset != 0]).agg(
    rmse=("rmse", "mean"), max_settled=("max_err_settled", "mean"), worst_settled=("max_err_settled", "max"),
    conv_min=("conv_time_s", lambda s: s.mean() / 60))
summary.index = summary.index.set_names(["method", "wrong start"])
print((summary * [100, 100, 100, 1]).round(2).to_string())
print("\nBy temperature, RMSE from all starts (%)")
print((corr.pivot_table(index="ambient_c", columns="method", values="rmse") * 100).round(2).to_string())
