# Does the model handle recharging, and does seeing charging in pretraining help?
# Two backbones with the same setup and step count: 04's, pretrained on driving only, and
# one pretrained on driving plus the 02b cells with plug-in charging stops. Both are tested
# with no HG2 fine-tuning on
#   - held-out simulated charging cells (40-minute windows, ±30% starts), and
#   - 14 real HG2 sequences: the last hour of a test drive, a full 1C recharge at 25 °C,
#     and the first hour of the next drive file (data.hg2_recharge_runs).
# Run from the repo root: python scripts/06_recharging.py
# Safe to stop and rerun: training checkpoints.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics
from soc_observer.model import Encoder, SocFilter

OUT = Path("results/06_recharging")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# same as 04, so the only difference between the two backbones is the charging data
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
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}


def new_model():
    return SocFilter(Encoder(config["d_model"], config["n_layers"], config["n_heads"]), config["d_model"],
                     config["delta_max_per_s"], config["head_kind"], config["circuit_features"]).to(device)


# ---------------------------------------------------------------- data

drive, _ = data.load_sim_cells("data/sim/pilot")
charge, _ = data.load_sim_cells("data/sim/pilot_charge")
train.add_sim_ecm(drive)
train.add_sim_ecm(charge)
charge_val = [r for r in charge if data.is_sim_test(r)]
mixed_train = [r for r in drive + charge if not data.is_sim_test(r)]
val_batch = train.make_batch(charge_val, 512, np.random.default_rng(1234))
print(f"{len(mixed_train)} drive+charge training runs, {len(charge_val)} held-out charging runs")

# ---------------------------------------------------------------- the two backbones

drive_only = new_model()
drive_only.load_state_dict(torch.load("results/04_pretrain/backbone.pt", map_location=device))
torch.manual_seed(config["seed"])
with_charge = new_model()
train.train(with_charge, mixed_train, val_batch, config, OUT / "backbone_charge")
models = {"drive_only": drive_only, "with_charge": with_charge}

# ---------------------------------------------------------------- simulated charging cells

rng = np.random.default_rng(1234)
window_runs = []
for i in range(512):
    state = rng.bit_generator.state
    window_runs.append(charge_val[int(rng.integers(len(charge_val)))])
    rng.bit_generator.state = state
    train.make_batch(charge_val, 1, rng)
truth = val_batch["soc_true"][:, train.START_S:].numpy()
mask = val_batch["mask"][:, train.START_S:].numpy()
dsoc = val_batch["dsoc"][:, train.START_S:].numpy()
charging_s = ((dsoc < -0.1 / 3600) * mask).sum(1)  # seconds charging faster than 0.1C in the unroll
ests = {}
with torch.no_grad():
    for name, model in models.items():
        model.eval()
        parts = []
        for i in range(0, 512, 64):
            part = {k: v[i:i + 64].to(device) for k, v in val_batch.items()}
            parts.append(model(part, train.START_TOKEN)["soc"].cpu().numpy())
        ests[name] = np.concatenate(parts)
ekf = np.zeros_like(truth)
for i, r in enumerate(window_runs):
    n = int(mask[i].sum()) + train.START_S
    x = val_batch["x"][i, train.START_S - 1:n].numpy()
    w = {"V": x[:, 0] * 0.4 + 3.6, "I": x[:, 1] * 2 * r["q_nom"], "q_nom": r["q_nom"], "ocv_v": r["ocv_v"]}
    ekf[i, :n - train.START_S] = ecm.run_ekf(w, float(val_batch["soc0"][i]), r["ecm"], **EKF_NOISE)[1:]
ests["ekf"] = ekf

late = slice(truth.shape[1] // 3, None)
rows = []
for subset, keep in [("all windows", charging_s >= 0), ("windows with 5+ min charging", charging_s >= 300)]:
    for name, est in ests.items():
        err = (est - truth) * mask
        rows.append({"subset": subset, "windows": int(keep.sum()), "method": name,
                     "rmse": np.sqrt((err[keep] ** 2).sum() / mask[keep].sum()),
                     "rmse_settled": np.sqrt((err[keep][:, late] ** 2).sum() / mask[keep][:, late].sum()),
                     "worst_settled": np.abs(err[keep][:, late]).max()})
sim = pd.DataFrame(rows)
sim.to_csv(OUT / "sim_charging.csv", index=False)
print("\nHeld-out simulated charging cells, corrupted, ±30% starts (%)")
show = sim.copy()
show[["rmse", "rmse_settled", "worst_settled"]] *= 100
print(show.round(2).to_string(index=False))

# ---------------------------------------------------------------- real HG2 recharge sequences

hg2 = data.hg2_drive_runs()
circuit_at = train.hg2_circuits([r for r in hg2 if not data.is_test(r)])
seqs = data.hg2_recharge_runs()
START = 600  # 10 minutes of history before scoring starts
rows = []
for clean in seqs:
    m = circuit_at(clean["ambient_c"])
    for condition, run in [("clean", clean), ("corrupted", data.corrupt_inputs(clean, data.test_rng(clean)))]:
        run = {**run, "ecm": m}
        tail = {"V": run["V"][START:], "I": run["I"][START:], "q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
        for off in [0.0, -0.2, 0.2]:
            soc0 = float(np.clip(clean["soc"][START] + off, 0, 1))
            est = {"cc": ecm.coulomb_count(tail, soc0), "ekf": ecm.run_ekf(tail, soc0, m, **EKF_NOISE)}
            for name, model in models.items():
                est[name] = train.model_on_file(model, run, START, soc0, device)
            for method, e in est.items():
                ref = clean["soc"][START:START + len(e)]
                e = e[:len(ref)]
                phase = clean["phase"][START:START + len(e)]
                err = np.abs(e - ref)
                end_charge = np.where(phase == 1)[0][-1]
                rows.append({"name": clean["name"], "ambient_c": clean["ambient_c"], "condition": condition,
                             "soc0_offset": off, "method": method, **soc_metrics(e, ref),
                             "rmse_drive_before": np.sqrt(np.mean(err[phase == 0] ** 2)),
                             "rmse_charge": np.sqrt(np.mean(err[phase == 1] ** 2)),
                             "rmse_drive_after": np.sqrt(np.mean(err[phase == 2] ** 2)),
                             "err_end_of_charge": e[end_charge] - ref[end_charge]})
    pd.DataFrame(rows).to_csv(OUT / "hg2_recharge.csv", index=False)
    print(f"  {clean['name']} done")

real = pd.DataFrame(rows)
corr = real[real.condition == "corrupted"]
print("\nReal HG2 drive, recharge, drive sequences, corrupted inputs, all starts (%)")
cols = ["rmse", "max_err_settled", "rmse_drive_before", "rmse_charge", "rmse_drive_after"]
summary = corr.groupby("method")[cols].mean() * 100
summary["mean |error| at end of charge"] = corr.groupby("method").err_end_of_charge.apply(lambda s: s.abs().mean()) * 100
print(summary.round(2).to_string())
print("\nSame, by ambient temperature, RMSE (%)")
print((corr.pivot_table(index="ambient_c", columns="method", values="rmse") * 100).round(2).to_string())
