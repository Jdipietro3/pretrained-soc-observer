# Baseline trained on real data only: the feedforward network published with the HG2 dataset
# (Vidal, Kollmeyer et al., SAE 2020-01-1181), trained on the same 1, 2, 4 and 8 file draws
# as 05, plus all 48 pool files as the "lots of real data" reference.
# Copied from their MATLAB script in the download: inputs V, I, T and the trailing 500 s means
# of V and I; layers 55 tanh, 55 leaky ReLU (0.3), output clipped to [0, 1]; Adam at 0.01 with
# step decay, gradients clipped at 1. Two differences: minibatches instead of one full batch
# (so it runs on a CPU in minutes), and training noise from our corrupt_inputs instead of
# their ±4 mV, ±110 mA, ±5 °C, so every model here trains on the same sensor-error model.
# It needs no starting SoC, so its rows are the same for every start offset.
# Runs on the CPU. Run from the repo root: python scripts/07_fnn_baseline.py
# Safe to stop and rerun: the CSV is rewritten after every trial and finished ones are skipped.
# Each trained network is saved to nets/, so 09 can score it on clean inputs and the noise sweep.
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data
from soc_observer.metrics import soc_metrics

OUT = Path("results/07_fnn_baseline")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "nets").mkdir(exist_ok=True)
torch.set_num_threads(4)  # the GPU queue needs the other cores for its EKF runs

config = {
    "hidden": 55,
    "avg_window_s": 500,
    "noisy_copies": 4,  # plus the clean file
    "steps": 20000,
    "batch_size": 4096,
    "lr": 0.01,
    "lr_drops": [10000, 16000],  # ×0.1 at each
    "weight_decay": 1e-5,
}
n_files_list = [1, 2, 4, 8, 48]
seeds = [0, 1, 2, 3, 4]


def features(run):
    """V, I, T and the trailing means of V and I, from the start of the file (1 Hz)."""
    w = config["avg_window_s"]
    out = [run["V"], run["I"], run["T"]]
    for x in [run["V"], run["I"]]:
        c = np.cumsum(np.concatenate([[0.0], x]))
        n = np.minimum(np.arange(1, len(x) + 1), w)
        out.append((c[1:] - c[np.arange(1, len(x) + 1) - n]) / n)
    return np.stack(out, 1).astype(np.float32)


def train_fnn(files, seed):
    rng = np.random.default_rng([seed, len(files), 7])
    X, Y = [], []
    for f in files:
        for copy in range(config["noisy_copies"] + 1):
            run = f if copy == 0 else data.corrupt_inputs(f, rng)
            X.append(features(run))
            Y.append(f["soc"].astype(np.float32))
    X, Y = np.concatenate(X), np.concatenate(Y)
    mean, std = X.mean(0), X.std(0) + 1e-6
    X = torch.tensor((X - mean) / std)
    Y = torch.tensor(Y)

    torch.manual_seed(seed)
    h = config["hidden"]
    net = nn.Sequential(nn.Linear(5, h), nn.Tanh(), nn.Linear(h, h), nn.LeakyReLU(0.3), nn.Linear(h, 1))
    opt = torch.optim.Adam(net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, config["lr_drops"], 0.1)
    gen = torch.Generator().manual_seed(seed)
    for step in range(config["steps"]):
        idx = torch.randint(len(X), (config["batch_size"],), generator=gen)
        pred = net(X[idx])[:, 0].clamp(0, 1)
        loss = ((pred - Y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    net.eval()
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, OUT / "nets" / f"n{len(files)}_seed{seed}.pt")
    return lambda run: net(torch.tensor((features(run) - mean) / std))[:, 0].clamp(0, 1).detach().numpy(), float(loss)


# ---------------------------------------------------------------- data

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
test = [r for r in hg2 if data.is_test(r)]
test_corrupted = [(clean, data.corrupt_inputs(clean, data.test_rng(clean))) for clean in test]
print(f"{len(pool)} pool files, {len(test)} test files")

# ---------------------------------------------------------------- learning curve

results_path = OUT / "results.csv"
results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
done = set() if results.empty else set(zip(results.n_files, results.seed))

for n_files in n_files_list:
    for seed in seeds:
        if (n_files, seed) in done:
            continue
        # the same draw as 05 for the same (seed, n_files)
        if n_files == len(pool):
            files = pool
            names = "all pool files"
        else:
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            names = ", ".join(f["name"] for f in files)
        t0 = time.time()
        predict, last_loss = train_fnn(files, seed)
        rows = []
        for clean, run in test_corrupted:
            start = int(np.argmax(clean["soc"] <= 0.8))
            est = predict(run)[start:]
            ref = clean["soc"][start:]
            res = soc_metrics(est, ref)
            scale = data.Q_REF_AH / clean["q_usable"]
            for off in [0.0, -0.2, 0.2]:
                rows.append({"name": clean["name"], "ambient_c": clean["ambient_c"], "profile": clean["profile"],
                             "condition": "corrupted", "soc0_offset": off, "method": "fnn", **res,
                             "rmse_usable": res["rmse"] * scale, "max_err_usable": res["max_err"] * scale,
                             "n_files": n_files, "seed": seed, "files": names})
        res = pd.DataFrame(rows)
        results = pd.concat([results, res], ignore_index=True)
        results.to_csv(results_path, index=False)
        print(f"{n_files} files, seed {seed}: RMSE {res.rmse.mean()*100:.2f}%, worst settled "
              f"{res.max_err_settled.max()*100:.1f}%, 0 °C RMSE {res[res.ambient_c == 0].rmse.mean()*100:.2f}%  "
              f"(train loss {last_loss:.1e}, {time.time() - t0:.0f} s)  {names[:80]}")

# ---------------------------------------------------------------- summary

print("\nFNN, mean RMSE over test files (%), corrupted inputs; ± is the spread over seeds")
per_seed = results.groupby(["n_files", "seed"]).rmse.mean().unstack("seed") * 100
print(pd.DataFrame({"mean": per_seed.mean(1), "seed sd": per_seed.std(1)}).round(2).to_string())
print("\nWorst error after 20 minutes, held-out 0 °C files (%)")
cold = results[results.ambient_c == 0]
print((cold.groupby("n_files").max_err_settled.max() * 100).round(1).to_string())
