# Second cell, part 2: the FNN baseline (07's settings exactly) on the Panasonic pool, for the
# same file draws as 11, plus all 33 pool files. Saves each network to nets/; 13 scores them.
# Runs on the CPU. Run from the repo root: python scripts/12_panasonic_fnn.py
# Safe to stop and rerun: finished networks are skipped.
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

OUT = Path("results/12_panasonic_fnn")
(OUT / "nets").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)  # the GPU job needs the other cores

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
n_files_list = [1, 2, 4, 8, 33]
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


def train_fnn(files, seed, path):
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
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, path)
    return float(loss)


pool = [r for r in data.pana_drive_runs() if not data.pana_is_test(r)]
print(f"{len(pool)} pool files")
for n_files in n_files_list:
    for seed in seeds:
        path = OUT / "nets" / f"n{n_files}_seed{seed}.pt"
        if path.exists():
            continue
        # the same draw as 11 for the same (seed, n_files)
        files = pool if n_files == len(pool) else [
            pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
        t0 = time.time()
        loss = train_fnn(files, seed, path)
        print(f"{n_files} files, seed {seed}: train loss {loss:.1e} ({time.time() - t0:.0f} s)")
