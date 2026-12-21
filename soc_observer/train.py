"""Batches, losses, the unrolled training loop (with checkpoints) and window evaluation.

A training window is 40 minutes: 10 minutes of history for the encoder, then 30 minutes
(180 tokens) where the filter runs from a perturbed starting SoC.
"""
import math
import os
import socket
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter

from soc_observer import data, ecm
from soc_observer.model import HISTORY_TOKENS, TOKEN_S

WINDOW_S = 2400
START_TOKEN = HISTORY_TOKENS
START_S = START_TOKEN * TOKEN_S


def add_sim_ecm(runs):
    """Circuit parameters for each simulated run, from its cell's *other* runs (nearest in
    temperature), so a run's own labels never shape its features. Also precomputes the RC current."""
    fits = [ecm.fit_ecm([r]) for r in runs]
    by_cell = defaultdict(list)
    for r, f in zip(runs, fits):
        by_cell[r["cell_id"]].append((r, f))
    for r, f in zip(runs, fits):
        others = [(o["ambient_c"], fo) for o, fo in by_cell[r["cell_id"]] if o is not r]
        r["ecm"] = ecm.ecm_nearest(others, r["ambient_c"]) if others else f
        r["rc"] = ecm.rc_current(r["I"], r["ecm"]["tau"])


def make_batch(runs, n, rng, max_offset=0.3, corrupt=True):
    """n random 40-minute windows as CPU tensors. Inputs get fresh sensor errors; labels stay clean.

    Runs shorter than a window are padded and masked. The starting estimate is the true SoC
    at the start of the unroll plus a uniform error of up to max_offset.
    """
    x = np.zeros((n, WINDOW_S, 3), np.float32)
    dsoc = np.zeros((n, WINDOW_S), np.float32)
    vpart = np.zeros((n, WINDOW_S // TOKEN_S), np.float32)
    vtok = np.zeros((n, WINDOW_S // TOKEN_S), np.float32)
    soc_true = np.zeros((n, WINDOW_S), np.float32)
    mask = np.zeros((n, WINDOW_S), np.float32)
    ocv = np.zeros((n, 101), np.float32)
    soc0 = np.zeros(n, np.float32)
    for b in range(n):
        r = runs[rng.integers(len(runs))]
        s = int(rng.integers(0, max(len(r["t"]) - WINDOW_S, 0) + 1))
        w = {k: r[k][s:s + WINDOW_S] for k in ["V", "I", "T", "soc"]}
        w["q_nom"] = r["q_nom"]
        if corrupt:
            w = data.corrupt_inputs(w, rng)
        m = r["ecm"]
        a = math.exp(-1.0 / m["tau"])
        rc0 = r["rc"][s - 1] if s > 0 else 0.0
        rc = lfilter([1 - a], [1, -a], w["I"], zi=[a * rc0])[0]  # from the corrupted current
        valid = len(w["V"])
        pad = lambda v, fill=None: np.pad(v, (0, WINDOW_S - valid), mode="edge" if fill is None else "constant")
        V, I, T, soc, rc = pad(w["V"]), pad(w["I"], 0), pad(w["T"]), pad(w["soc"]), pad(rc)
        x[b] = np.stack([(V - 3.6) / 0.4, I / w["q_nom"] / 2, (T - 15) / 20], 1)
        dsoc[b] = I / 3600 / w["q_nom"]
        vpart[b] = (V + m["r0"] * I + m["r1"] * rc).reshape(-1, TOKEN_S).mean(1)
        vtok[b] = V.reshape(-1, TOKEN_S).mean(1)  # measured voltage, no circuit model
        soc_true[b] = soc
        mask[b, :valid] = 1
        ocv[b] = r["ocv_v"]
        soc0[b] = np.clip(soc[START_S - 1] + rng.uniform(-max_offset, max_offset), 0, 1)
    names = ["x", "dsoc", "vpart", "vtok", "soc_true", "mask", "ocv", "soc0"]
    return {k: torch.from_numpy(v) for k, v in zip(names, [x, dsoc, vpart, vtok, soc_true, mask, ocv, soc0])}


# ---------------------------------------------------------------- losses

def data_loss(out, batch, lambda_max):
    """MSE over every unrolled second, plus the squared max error over the last two thirds.
    The first third is left out of the max: a 30% start takes about 60 tokens to remove."""
    err = (out["soc"] - batch["soc_true"][:, START_S:]) * batch["mask"][:, START_S:]
    mse = (err ** 2).sum() / batch["mask"][:, START_S:].sum()
    late = err[:, err.shape[1] // 3:].abs().max(1).values
    return mse + lambda_max * (late ** 2).mean()


def token_mask(batch):
    return batch["mask"][:, START_S + TOKEN_S - 1::TOKEN_S]


def voltage_loss(out, batch):
    """Label-free: the circuit model's voltage at the estimated SoC should match the measured
    voltage, weighted down where the OCV curve is flat and voltage says little about SoC."""
    tm = token_mask(batch)
    w = out["slope"].clamp(0, 1)  # dOCV/dSoC in V per unit SoC; 1 V/unit is steep
    return (w * out["v_resid"] ** 2 * tm).sum() / tm.sum()


def correction_loss(out, batch):
    tm = token_mask(batch)
    return (out["delta"].abs() * tm).sum() / tm.sum()


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate_windows(model, batch, device, chunk=64):
    """Errors on a fixed set of windows: RMSE over the unroll, and RMSE and worst error over the
    last two thirds (after the starting error should be gone). Coulomb counting from the same
    perturbed start is included for reference."""
    model.eval()
    errs, cc_errs = [], []
    for i in range(0, len(batch["soc0"]), chunk):
        part = {k: v[i:i + chunk].to(device) for k, v in batch.items()}
        est = model(part, START_TOKEN)["soc"]
        truth = part["soc_true"][:, START_S:]
        m = part["mask"][:, START_S:]
        errs.append(((est - truth) * m).cpu())
        cc = part["soc0"][:, None] - part["dsoc"][:, START_S:].cumsum(1)
        cc_errs.append(((cc - truth) * m).cpu())
    err, cc_err = torch.cat(errs), torch.cat(cc_errs)
    m = batch["mask"][:, START_S:]
    late = slice(err.shape[1] // 3, None)
    rmse = lambda e, mm: float(torch.sqrt((e ** 2).sum() / mm.sum()))
    return {
        "val_rmse": rmse(err, m),
        "val_rmse_settled": rmse(err[:, late], m[:, late]),
        "val_max_settled": float(err[:, late].abs().max()),
        "cc_rmse": rmse(cc_err, m),
    }


# ---------------------------------------------------------------- training

def claim(out_dir):
    """Take a lock on a run so several workers can share one script on a big GPU: each skips
    runs another live worker holds. A lock left by a dead worker is taken over. On Windows
    (one worker per script) any existing lock is stale."""
    lock = out_dir / "lock"
    me = f"{socket.gethostname()} {os.getpid()}"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode())
        os.close(fd)
        return True
    except FileExistsError:
        host, pid = (lock.read_text().split() + ["", "0"])[:2]
        if os.name == "posix" and host == socket.gethostname() and pid.isdigit() and int(pid) != os.getpid():
            try:
                os.kill(int(pid), 0)  # signal 0 only checks the process exists (posix only)
                return False
            except ProcessLookupError:
                pass
            except PermissionError:
                return False
        lock.write_text(me)
        return True


def train(model, train_runs, val_batch, config, out_dir):
    """Train with AdamW, warmup then cosine decay, and gradient clipping. Checkpoints every
    config["ckpt_every"] steps (atomically) and resumes from out_dir/checkpoint.pt if it exists,
    so a laptop shutdown loses at most that many steps. Returns the log as a DataFrame."""
    device = next(model.parameters()).device
    out_dir.mkdir(parents=True, exist_ok=True)
    if not claim(out_dir):
        print("  another worker has this run, skipped")
        return None
    steps = config["steps"]
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    warmup = config["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(config["seed"])
    step, log, best = 0, [], float("inf")

    ckpt_path = out_dir / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        rng.bit_generator.state = ckpt["rng"]
        torch.set_rng_state(ckpt["torch_rng"].cpu())  # map_location moved it to the GPU
        step, log, best = ckpt["step"], ckpt["log"], ckpt["best"]
        print(f"  resumed from step {step}")

    while step < steps:
        model.train()
        batch = {k: v.to(device) for k, v in make_batch(train_runs, config["batch_size"], rng).items()}
        out = model(batch, START_TOKEN)
        ramp = min(1.0, step / (config["ramp_frac"] * steps))  # start data-only, then bring the other terms in
        loss = (data_loss(out, batch, config["lambda_max"])
                + ramp * config["lambda_voltage"] * voltage_loss(out, batch)
                + ramp * config["lambda_correction"] * correction_loss(out, batch))
        opt.zero_grad()
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # unrolled recursions spike
            opt.step()
        else:
            print(f"  step {step}: non-finite loss, skipped")
        sched.step()
        step += 1

        if step % config["val_every"] == 0 or step == steps:
            row = {"step": step, "loss": float(loss.detach()), **evaluate_windows(model, val_batch, device)}
            log.append(row)
            print(f"  step {step:5d}  loss {row['loss']:.2e}  val RMSE {row['val_rmse'] * 100:.2f}%"
                  f"  settled {row['val_rmse_settled'] * 100:.2f}%  worst settled {row['val_max_settled'] * 100:.1f}%"
                  f"  (CC {row['cc_rmse'] * 100:.1f}%)")
            if row["val_rmse"] < best:
                best = row["val_rmse"]
                torch.save(model.state_dict(), out_dir / "best.pt")
            pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
        if step % config["ckpt_every"] == 0 or step == steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "step": step, "log": log, "best": best}, tmp)
            os.replace(tmp, ckpt_path)
    (out_dir / "lock").unlink(missing_ok=True)
    return pd.DataFrame(log)


# ---------------------------------------------------------------- whole HG2 files

def hg2_circuits(fit_runs, fit=ecm.fit_ecm):
    """A function giving circuit parameters at any temperature from these HG2 files only:
    fitted where there are files, interpolated (Arrhenius) between fitted temperatures that
    bracket it, and otherwise scaled from the nearest fitted temperature. fit is ecm.fit_ecm
    (1-RC) or ecm.fit_ecm2 (2-RC)."""
    fitted = {amb: fit([r for r in fit_runs if r["ambient_c"] == amb])
              for amb in sorted({r["ambient_c"] for r in fit_runs})}

    def at(ambient_c):
        if ambient_c in fitted or (min(fitted) < ambient_c < max(fitted)):
            return ecm.ecm_at(fitted, ambient_c)
        return ecm.ecm_nearest(list(fitted.items()), ambient_c)
    return at


def cell_temp_circuits(fit_runs):
    """Like hg2_circuits, but each temperature's fit is keyed by the mean measured cell
    temperature of its files (the cell runs a few degrees above the chamber), so a lookup by
    measured temperature gets the right circuit. Outside the fitted range resistances scale
    with an activation energy fitted to these files' R0, not a fixed 30 kJ/mol."""
    groups = {}
    for r in fit_runs:
        groups.setdefault(r["ambient_c"], []).append(r)
    fitted = {float(np.mean(np.concatenate([r["T"] for r in g]))): ecm.fit_ecm(g) for g in groups.values()}
    temps = sorted(fitted)
    ea = 30e3
    if len(temps) > 1:
        inv = np.array([1 / (t + 273.15) for t in temps])
        ea = float(np.polyfit(inv, np.log([fitted[t]["r0"] for t in temps]), 1)[0] * 8.314)

    def at(temp_c):
        temp_c = float(temp_c)
        if temps[0] <= temp_c <= temps[-1]:
            return ecm.ecm_at(fitted, temp_c)
        return ecm.ecm_nearest(list(fitted.items()), temp_c, ea)
    return at


def with_circuit(runs, circuit_at):
    """Copies of the runs carrying a circuit model and its RC current, ready for make_batch."""
    out = []
    for r in runs:
        m = circuit_at(r["ambient_c"])
        out.append({**r, "ecm": m, "rc": ecm.rc_current(r["I"], m["tau"])})
    return out


@torch.no_grad()
def model_on_file(model, run, start, soc0, device):
    """Run the filter over a whole file from second `start`, where the estimate is soc0.

    Matches the baselines: est[0] is soc0 and lines up with run["soc"][start]. The file before
    `start` is the encoder's history. A few seconds are trimmed from each end so tokens line
    up, so compare against run["soc"][start:start + len(est)].
    """
    model.eval()
    cut = (start + 1) % TOKEN_S
    n = (len(run["V"]) - cut) // TOKEN_S * TOKEN_S
    V, I, T = (run[k][cut:cut + n].astype(float) for k in ["V", "I", "T"])
    m = run["ecm"]
    rc = ecm.rc_current(I, m["tau"])
    arrays = {
        "x": np.stack([(V - 3.6) / 0.4, I / run["q_nom"] / 2, (T - 15) / 20], 1)[None],
        "dsoc": (I / 3600 / run["q_nom"])[None],
        "vpart": (V + m["r0"] * I + m["r1"] * rc).reshape(-1, TOKEN_S).mean(1)[None],
        "vtok": V.reshape(-1, TOKEN_S).mean(1)[None],
        "ocv": np.asarray(run["ocv_v"])[None],
        "soc0": np.array([soc0]),
    }
    batch = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in arrays.items()}
    soc = model(batch, (start + 1 - cut) // TOKEN_S)["soc"][0].cpu().numpy()
    return np.concatenate([[soc0], soc])


def evaluate_hg2(models, test_runs, circuit_at, device, ekf_noise, offsets=(0.0, -0.2, 0.2), start_soc=0.8):
    """One row per test file × condition × starting offset × method, scored like experiment 0.

    models maps a name to a SocFilter. Coulomb counting and the EKF (with the same circuit the
    models get) run on the identical corrupted inputs. Scoring starts at the first second at
    or below start_soc.
    """
    from soc_observer.metrics import soc_metrics
    rows = []
    for clean in test_runs:
        start = int(np.argmax(clean["soc"] <= start_soc))
        m = circuit_at(clean["ambient_c"])
        for condition, run in [("clean", clean), ("corrupted", data.corrupt_inputs(clean, data.test_rng(clean)))]:
            run = {**run, "ecm": m}
            tail = {k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
            for off in offsets:
                soc0 = float(np.clip(clean["soc"][start] + off, 0, 1))
                ests = {"cc": ecm.coulomb_count(tail, soc0), "ekf": ecm.run_ekf(tail, soc0, m, **ekf_noise)}
                for name, model in models.items():
                    ests[name] = model_on_file(model, run, start, soc0, device)
                for method, est in ests.items():
                    ref = clean["soc"][start:start + len(est)]
                    res = soc_metrics(est[:len(ref)], ref)
                    scale = data.Q_REF_AH / clean["q_usable"]
                    rows.append({"name": clean["name"], "ambient_c": clean["ambient_c"], "profile": clean["profile"],
                                 "condition": condition, "soc0_offset": off, "method": method, **res,
                                 "rmse_usable": res["rmse"] * scale, "max_err_usable": res["max_err"] * scale})
    return pd.DataFrame(rows)
