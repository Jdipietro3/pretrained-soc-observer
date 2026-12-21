# A stronger FNN baseline, added after outside review (Gemini, December 18). 07 copies the
# published network, whose output is clipped to [0, 1] during training too; every file starts
# at 100%, so predictions above 1 get no gradient. This version clips only at inference, and
# trains on 20 noisy copies of each file instead of 4. Everything else is 07's (and 12's).
# Both cells, same file draws as 05 and 11, plus every pool file. Saves networks only; 09 and
# 13 score them as "fnn_v2". CPU.
# Run from the repo root: python scripts/07b_fnn_v2.py
# Safe to stop and rerun: finished networks are skipped.
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

OUT = Path("results/07b_fnn_v2")
torch.set_num_threads(4)

config = {
    "hidden": 55,
    "avg_window_s": 500,
    "noisy_copies": 20,  # plus the clean file
    "steps": 20000,
    "batch_size": 4096,
    "lr": 0.01,
    "lr_drops": [10000, 16000],
    "weight_decay": 1e-5,
}
seeds = [0, 1, 2, 3, 4]
cells = {"hg2": (data.hg2_drive_runs, data.is_test), "panasonic": (data.pana_drive_runs, data.pana_is_test)}


def features(run):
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
        loss = ((net(X[idx])[:, 0] - Y[idx]) ** 2).mean()  # no clipping while training
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, path)
    return float(loss)


for cell, (load, is_test) in cells.items():
    pool = [r for r in load() if not is_test(r)]
    (OUT / cell / "nets").mkdir(parents=True, exist_ok=True)
    for n_files in [1, 2, 4, 8, len(pool)]:
        for seed in seeds:
            path = OUT / cell / "nets" / f"n{n_files}_seed{seed}.pt"
            if path.exists():
                continue
            files = pool if n_files == len(pool) else [
                pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            t0 = time.time()
            loss = train_fnn(files, seed, path)
            print(f"{cell}, {n_files} files, seed {seed}: train loss {loss:.1e} ({time.time() - t0:.0f} s)")
