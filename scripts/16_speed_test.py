# What the accuracy costs: compute, memory and CPU time of every estimator, and how much int8
# quantization of the transformer gives up. Run on one CPU thread, since a BMS runs on a small CPU, not a GPU.
#   cost: parameters, weight memory (float32 and int8), multiply-adds per second of data (counted
#     with forward hooks; the EKF's counted by hand from ecm.run_ekf), and measured CPU time per
#     hour of data over the 16 HG2 test files. The transformer is also timed recomputing its whole
#     10-minute window every token, the simplest way to deploy it; processing a file at once costs
#     what a cached (streaming) deployment would.
#   int8: dynamic quantization of the fine-tuned transformer (4x smaller weights), scored on the HG2
#     test files as 09 scores them, against the same models in float32.
# The Python EKF loop is slow per step because it's Python; its multiply-add count is the fair
# comparison. Laptop CPU (Ryzen), PyTorch CPU build of the same version.
# Run from the repo root: python scripts/16_speed_test.py (--cost for the cost table only)
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics
from soc_observer.model import Block, Encoder, GRUEncoder, RawTokens, SocFilter, TokenMeans, HISTORY_TOKENS

OUT = Path("results/16_speed_test")
OUT.mkdir(parents=True, exist_ok=True)
device = "cpu"
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
test = [r for r in hg2 if data.is_test(r)]
circuits = train.hg2_circuits(pool)
inputs = [(clean, {**data.corrupt_inputs(clean, data.test_rng(clean)), "ecm": circuits(clean["ambient_c"])})
          for clean in test]
hours = sum(len(c["V"]) for c in test) / 3600
print(f"{len(test)} test files, {hours:.1f} hours of data")


def filter_from(path, build):
    model = build()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    return model.eval()


def fnn_from(path):
    saved = torch.load(path, weights_only=False)
    net = nn.Sequential(nn.Linear(5, 55), nn.Tanh(), nn.Linear(55, 55), nn.LeakyReLU(0.3), nn.Linear(55, 1))
    net.load_state_dict(saved["net"])
    net.eval()

    def estimate(run, start, soc0):
        x = [run["V"], run["I"], run["T"]]
        for v in [run["V"], run["I"]]:
            c = np.cumsum(np.concatenate([[0.0], v]))
            n = np.minimum(np.arange(1, len(v) + 1), 500)
            x.append((c[1:] - c[np.arange(1, len(v) + 1) - n]) / n)
        x = (np.stack(x, 1).astype(np.float32) - saved["mean"]) / saved["std"]
        with torch.no_grad():
            return net(torch.tensor(x))[:, 0].clamp(0, 1).numpy()[start:]
    return net, estimate


def count_macs(module, run_fn):
    """Multiply-adds of every Linear, GRU and attention call while run_fn runs."""
    total = [0]
    hooks = []
    for m in module.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(
                lambda m, i, o: total.__setitem__(0, total[0] + i[0].numel() // m.in_features * m.in_features * m.out_features)))
        elif isinstance(m, nn.GRUCell):
            hooks.append(m.register_forward_hook(
                lambda m, i, o: total.__setitem__(0, total[0] + i[0].shape[0] * 3 * (m.input_size + m.hidden_size) * m.hidden_size)))
        elif isinstance(m, nn.GRU):
            hooks.append(m.register_forward_hook(
                lambda m, i, o: total.__setitem__(0, total[0] + i[0].shape[0] * i[0].shape[1] * m.num_layers * 3
                                                  * (m.input_size + m.hidden_size) * m.hidden_size)))
        elif isinstance(m, Block):  # attention scores and weighted values within the 60-token window
            hooks.append(m.register_forward_hook(
                lambda m, i, o: total.__setitem__(0, total[0] + i[0].shape[0] * 2 * i[0].shape[2]
                                                  * sum(min(p + 1, HISTORY_TOKENS) for p in range(i[0].shape[1])))))
    run_fn()
    for h in hooks:
        h.remove()
    return total[0]


def run_all(estimate, start=9):
    """Every method over whole files, from the end of the first 10 s token. Starting at 80% SoC, as
    the accuracy scoring does, would leave the first quarter of each file out of the count for the
    methods that begin at the start (EKF, recurrent head) but not for the others."""
    return [estimate(run, start, float(clean["soc"][start])) for clean, run in inputs]


def cpu_time(estimate, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            run_all(estimate)
        best = min(best, time.perf_counter() - t0)
    return best


def score(estimate):
    """09's main metric: RMSE after 20 minutes, corrupted inputs, starts at the truth and ±20%."""
    out = []
    for clean, run in inputs:
        start = int(np.argmax(clean["soc"] <= 0.8))
        for off in [0.0, -0.2, 0.2]:
            with torch.no_grad():
                est = estimate(run, start, float(np.clip(clean["soc"][start] + off, 0, 1)))
            ref = clean["soc"][start:start + len(est)]
            out.append(soc_metrics(est[:len(ref)], ref)["rmse_settled"])
    return float(np.mean(out))


# ---------------------------------------------------------------- cost of each estimator

torch.set_num_threads(1)
nets = {
    "transformer (ours)": ("results/05_finetune_hg2/n8_seed0_pretrained/checkpoint.pt",
                           lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False)),
    "small transformer": ("results/05b_more_baselines/hg2/n8_seed0_scratch_small/checkpoint.pt",
                          lambda: SocFilter(Encoder(32, 1, 2), 32, 0.002, "gru", False)),
    "GRU encoder (ablation)": ("results/05d_ablations/hg2/n8_seed0_gru_encoder/checkpoint.pt",
                               lambda: SocFilter(GRUEncoder(256, 2), 256, 0.002, "gru", False)),
    "GRU head only (ablation)": ("results/05d_ablations/hg2/n8_seed0_no_encoder/checkpoint.pt",
                                 lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False)),
    "linear observer (ablation)": ("results/05d_ablations/hg2/n8_seed0_linear/checkpoint.pt",
                                   lambda: SocFilter(TokenMeans(), 3, 0.002, "linear", False)),
}
rows = []
cc = lambda run, start, soc0: ecm.coulomb_count({"I": run["I"][start:], "q_nom": run["q_nom"]}, soc0)
ekf = lambda run, start, soc0: ecm.run_ekf({k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]},
                                           soc0, run["ecm"], **EKF_NOISE)
rows.append({"method": "coulomb counting", "parameters": 0, "macs_per_s": 1, "cpu_ms_per_hour": cpu_time(cc) / hours * 1e3})
# per second: covariance predict (27 + 27), measurement (9 + 3 + 3 + 9), states and OCV look-up (about 10)
rows.append({"method": "EKF, 1-RC (Python loop)", "parameters": 7, "macs_per_s": 88,
             "cpu_ms_per_hour": cpu_time(ekf) / hours * 1e3})
net, fnn = fnn_from("results/07b_fnn_v2/hg2/nets/n8_seed0.pt")
rows.append({"method": "FNN (fnn_v2)", "parameters": sum(p.numel() for p in net.parameters()),
             "macs_per_s": count_macs(net, lambda: run_all(fnn)) / (hours * 3600),
             "cpu_ms_per_hour": cpu_time(fnn) / hours * 1e3})
models = {}
for name, (path, build) in nets.items():
    model = filter_from(path, build)
    models[name] = model
    est = lambda run, start, soc0, m=model: train.model_on_file(m, run, start, soc0, device)
    row = {"method": name, "parameters": sum(p.numel() for p in model.parameters()),
           "macs_per_s": count_macs(model, lambda: run_all(est)) / (hours * 3600),
           "cpu_ms_per_hour": cpu_time(est) / hours * 1e3}
    if isinstance(model.encoder, Encoder):  # the whole window recomputed every 10 s token
        x = torch.randn(1, HISTORY_TOKENS * 10, 3)
        with torch.no_grad():
            model.encoder(x)
            t0 = time.perf_counter()
            for _ in range(50):
                model.encoder(x)
        row["window_recompute_ms_per_token"] = (time.perf_counter() - t0) / 50 * 1e3
        row["window_recompute_macs_per_s"] = count_macs(model.encoder, lambda: model.encoder(x)) / 10
    rows.append(row)
cost = pd.DataFrame(rows)
cost["weights_kb_fp32"] = cost.parameters * 4 / 1024
cost["weights_kb_int8"] = cost.parameters / 1024
cost.to_csv(OUT / "cost.csv", index=False)
print("\nCost per estimator (one CPU thread):")
print(cost.round(2).to_string(index=False))
if "--cost" in sys.argv:  # skip the int8 scoring, which takes much longer
    sys.exit()

# ---------------------------------------------------------------- int8 quantization

torch.set_num_threads(4)
rows = []
for n_files in [1, 8]:
    for seed in range(5):
        base = filter_from(f"results/05_finetune_hg2/n{n_files}_seed{seed}_pretrained/checkpoint.pt",
                           lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False))
        variants = {"float32": base,
                    "int8": torch.ao.quantization.quantize_dynamic(copy.deepcopy(base), {nn.Linear, nn.GRUCell}, dtype=torch.qint8)}
        for name, m in variants.items():
            r = score(lambda run, start, soc0, m=m: train.model_on_file(m, run, start, soc0, device))
            rows.append({"variant": name, "n_files": n_files, "seed": seed, "rmse_settled": r * 100})
            print(f"{name:24s} n{n_files} seed {seed}: RMSE after 20 min {r * 100:.2f}%")
shrink = pd.DataFrame(rows)
shrink.to_csv(OUT / "shrink.csv", index=False)
table = shrink.groupby(["variant", "n_files"]).rmse_settled.agg(["mean", "std"]).unstack().round(2)
print("\nfloat32 against int8, HG2 test, RMSE after 20 minutes (%), mean and spread over 5 seeds:")
print(table.to_string())
torch.set_num_threads(1)
q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(models["transformer (ours)"]), {nn.Linear, nn.GRUCell}, dtype=torch.qint8)
t = cpu_time(lambda run, start, soc0: train.model_on_file(q, run, start, soc0, device)) / hours * 1e3
print(f"\nint8 transformer, one CPU thread: {t:.0f} ms per hour of data")
(OUT / "tables.md").write_text("# Speed and size\n\n```\n" + cost.round(2).to_string(index=False) + "\n```\n\n```\n"
                               + table.to_string() + f"\n```\n\nint8 transformer: {t:.0f} ms per hour of data\n", encoding="utf-8")
