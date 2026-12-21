# One final scoring pass for every method, on identical inputs, so the comparison can't depend
# on which script scored what. Adds what 05, 07 and 08 left out:
#   clean inputs next to corrupted ones, and a noise sweep (every sensor error ×0.5 and ×2,
#   same error directions per file), to check the sensor-error model doesn't favour one method;
#   rmse_settled (after the first 20 minutes), so a method that needs a starting SoC isn't
#   charged for a wrong start when compared with one that doesn't (the FNN);
#   a best-case EKF with circuits fit on all 48 pool files, not just the drawn ones;
#   a temperature-scheduled EKF (circuit and OCV table follow the measured cell temperature,
#   like a BMS look-up table), which 06b showed matters once the cell's temperature moves.
# Models: 05's fine-tuned (pretrained, scratch), 08's fixed-cell ablation, 07's FNN nets, and
# the two zero-shot backbones. All use the final weights, as 05 and 08 did.
# Added after outside review (Gemini, December 18): the stronger EKF (01b, "ekf_v2"), the
# fixed FNN (07b, "fnn_v2"), scratch on all 48 files and a small scratch model (05b), and a
# voltage-sensor offset check (±5 mV on top of the usual errors) in voltage_offset.csv.
# Later: the pretrained model fine-tuned on all 48 files (05c), the match for scratch on all 48,
# 05d's ablations (method names abl_*), which change one part of the model each, and 05e's
# head-only fine-tune (pretrained_head), the transformer frozen.
# Run from the repo root after 05, 07 and 08 (and 01b, 05b, 04b, 04c, 05c, 05d, 05e, 05f, 05g, 07b): python scripts/09_evaluate.py
# Safe to stop and rerun: the CSV is rewritten after each group and finished groups are skipped.
import json
import zlib
import sys
import time
from pathlib import Path

import os

# torch's OpenMP threads and a multithreaded OpenBLAS clash: OpenBLAS printed millions of
# 'may hang' warnings into the droplet logs. One BLAS thread avoids it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics
from soc_observer.model import Encoder, GRUEncoder, RawTokens, SocFilter, TokenMeans

OUT = Path("results/09_evaluate")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

model_config = {"d_model": 128, "n_layers": 4, "n_heads": 4, "delta_max_per_s": 0.002,
                "head_kind": "gru", "circuit_features": False}
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}
EKF_V2_NOISE = json.loads(Path("results/01b_ekf_v2/hg2_noise.json").read_text())
V_OFFSETS = [("v_offset_+5mV", 0.005), ("v_offset_-5mV", -0.005)]
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]
# (condition, noise scale, starting offsets). Wrong starts only where they're informative.
CONDITIONS = [("clean", 0.0, [0.0]), ("corrupted", 1.0, [0.0, -0.2, 0.2]),
              ("noise_x0.5", 0.5, [0.0]), ("noise_x2", 2.0, [0.0])]

# ---------------------------------------------------------------- data and inputs

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
test = [r for r in hg2 if data.is_test(r)]
# every test file under every condition, built once; the corruption is seeded by file name
inputs = [(clean, cond, offsets, clean if scale == 0 else data.corrupt_inputs(clean, data.test_rng(clean), scale))
          for clean in test for cond, scale, offsets in CONDITIONS]
print(f"{len(test)} test files × {len(CONDITIONS)} conditions")


def score(estimate, circuit_at, inputs=inputs):
    """estimate(run, start, soc0) gives SoC from second `start`; one row per file, condition and start."""
    rows = []
    for clean, cond, offsets, run in inputs:
        start = int(np.argmax(clean["soc"] <= 0.8))
        run = {**run, "ecm": circuit_at(clean["ambient_c"])}
        for off in offsets:
            soc0 = float(np.clip(clean["soc"][start] + off, 0, 1))
            est = estimate(run, start, soc0)
            ref = clean["soc"][start:start + len(est)]
            res = soc_metrics(est[:len(ref)], ref)
            rows.append({"name": clean["name"], "ambient_c": clean["ambient_c"], "profile": clean["profile"],
                         "condition": cond, "soc0_offset": off, **res,
                         "rmse_usable": res["rmse"] * data.Q_REF_AH / clean["q_usable"]})
    return pd.DataFrame(rows)


def tail(run, start):
    return {k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}


def cc(run, start, soc0):
    return ecm.coulomb_count(tail(run, start), soc0)


def ekf(run, start, soc0):
    return ecm.run_ekf(tail(run, start), soc0, run["ecm"], **EKF_NOISE)


def ekf_tsched(circuit_at):
    def estimate(run, start, soc0):
        schedule = ecm.temperature_schedule(run["T"][start:], circuit_at, ocv_tables)
        return ecm.run_ekf(tail(run, start), soc0, schedule[0][0], **EKF_NOISE, schedule=schedule)
    return estimate


def ekf_v2(circuit_at):
    return lambda run, start, soc0: ecm.run_ekf_v2(run, start, soc0, circuit_at, ocv_tables, **EKF_V2_NOISE)


def filter_from(path, key=None, size=(128, 4, 4)):
    d, layers, heads = size
    model = SocFilter(Encoder(d, layers, heads), d, model_config["delta_max_per_s"], model_config["head_kind"],
                      model_config["circuit_features"]).to(device)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state[key] if key else state)
    return lambda run, start, soc0: train.model_on_file(model, run, start, soc0, device)


def fnn_from(path):
    saved = torch.load(path, weights_only=False)
    net = nn.Sequential(nn.Linear(5, 55), nn.Tanh(), nn.Linear(55, 55), nn.LeakyReLU(0.3), nn.Linear(55, 1))
    net.load_state_dict(saved["net"])
    net.eval()
    w = 500  # 07's trailing-mean window

    def estimate(run, start, soc0):  # needs no starting SoC
        x = [run["V"], run["I"], run["T"]]
        for v in [run["V"], run["I"]]:
            c = np.cumsum(np.concatenate([[0.0], v]))
            n = np.minimum(np.arange(1, len(v) + 1), w)
            x.append((c[1:] - c[np.arange(1, len(v) + 1) - n]) / n)
        x = (np.stack(x, 1).astype(np.float32) - saved["mean"]) / saved["std"]
        with torch.no_grad():
            return net(torch.tensor(x))[:, 0].clamp(0, 1).numpy()[start:]
    return estimate


def finished(path, steps):
    return path.exists() and torch.load(path, map_location="cpu", weights_only=False)["step"] == steps


# ---------------------------------------------------------------- what to score

pool_circuits = train.hg2_circuits(pool)
ocv_tables = data.hg2_ocv_tables()
groups = [("cc", -1, -1, lambda: cc, pool_circuits),
          ("ekf_pool", -1, -1, lambda: ekf, pool_circuits),
          ("ekf_tsched_pool", -1, -1, lambda: ekf_tsched(pool_circuits), pool_circuits),
          ("ekf_v2_pool", -1, -1, lambda: ekf_v2(train.cell_temp_circuits(pool)), pool_circuits),
          ("zero_shot", -1, -1, lambda: filter_from("results/04_pretrain/backbone.pt"), pool_circuits),
          ("zero_shot_fixed", -1, -1, lambda: filter_from("results/08_fixed_ablation/backbone.pt"), pool_circuits)]
# 01c: 2-RC EKF, post hoc (after the December 19 literature review), on the same draws as the
# 1-RC filters. Reads the global ocv_tables when called, like the other EKFs.
EKF_2RC_PATH = Path("results/01c_ekf_2rc/hg2_noise.json")
if EKF_2RC_PATH.exists():
    EKF_2RC_NOISE = json.loads(EKF_2RC_PATH.read_text())

    def ekf_2rc(circuit_at):
        return lambda run, start, soc0: ecm.run_ekf_2rc(run, start, soc0, circuit_at, ocv_tables, **EKF_2RC_NOISE)
    groups.append(("ekf_2rc_pool", -1, -1, lambda: ekf_2rc(train.hg2_circuits(pool, ecm.fit_ecm2)), pool_circuits))
    for n_files in n_files_list:
        for seed in seeds:
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            groups.append(("ekf_2rc", n_files, seed, lambda f=files: ekf_2rc(train.hg2_circuits(f, ecm.fit_ecm2)),
                           train.hg2_circuits(files)))
# 04b: two more pretraining seeds, zero-shot
groups += [(f"zero_shot_bb{bb}", -1, -1, lambda bb=bb: filter_from(f"results/04b_pretrain_seeds/seed{bb}/backbone.pt"),
            pool_circuits) for bb in [1, 2] if Path(f"results/04b_pretrain_seeds/seed{bb}/backbone.pt").exists()]
for n_files in n_files_list:
    for seed in seeds:
        files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
        at = train.hg2_circuits(files)
        groups.append(("ekf", n_files, seed, lambda: ekf, at))
        groups.append(("ekf_tsched", n_files, seed, lambda at=at: ekf_tsched(at), at))
        groups.append(("ekf_v2", n_files, seed, lambda f=files: ekf_v2(train.cell_temp_circuits(f)), at))
        for method, folder, steps in [("pretrained", "05_finetune_hg2", 500), ("scratch", "05_finetune_hg2", 1500),
                                      ("pretrained_fixed", "08_fixed_ablation", 500)]:
            path = Path(f"results/{folder}/n{n_files}_seed{seed}_{method}/checkpoint.pt")
            groups.append((method, n_files, seed, (lambda p=path: filter_from(p, "model")) if finished(path, steps) else None, at))
for n_files in n_files_list + [len(pool)]:
    for seed in seeds:
        path = Path(f"results/07_fnn_baseline/nets/n{n_files}_seed{seed}.pt")
        groups.append(("fnn", n_files, seed, (lambda p=path: fnn_from(p)) if path.exists() else None, pool_circuits))
        path = Path(f"results/07b_fnn_v2/hg2/nets/n{n_files}_seed{seed}.pt")
        groups.append(("fnn_v2", n_files, seed, (lambda p=path: fnn_from(p)) if path.exists() else None, pool_circuits))
# 05b: scratch on every pool file, and the small model at every count
extra = [("scratch", [len(pool)], [0, 1, 2], 1500, (128, 4, 4)), ("scratch_long", [len(pool)], [0], 6000, (128, 4, 4)),
         ("scratch_small", n_files_list + [len(pool)], seeds, 1500, (32, 1, 2))]
extra = [(*e, "05b_more_baselines") for e in extra]
# 05c: the pretrained model fine-tuned on every pool file, the match for scratch on all files
extra += [("pretrained", [len(pool)], [0, 1, 2], 500, (128, 4, 4), "05c_pretrained_all"),
          ("pretrained_long", [len(pool)], [0], 2000, (128, 4, 4), "05c_pretrained_all")]
# 05e: the pretrained model with the transformer frozen, only the head fine-tuned
extra += [("pretrained_head", n_files_list, seeds, 500, (128, 4, 4), "05e_head_only")]
# 05f: the two extra backbones (04b), fine-tuned as 05 and 11 fine-tuned the first
extra += [(f"pretrained_bb{bb}", n_files_list, seeds, 500, (128, 4, 4), "05f_backbone_seeds") for bb in [1, 2]]
# 05g: 04c's backbone, pretrained on 10x the simulated cells
extra += [("pretrained_large", n_files_list, seeds, 500, (128, 4, 4), "05g_finetune_large")]
# 05h: 04d's data-scaling backbones (500 to 10,000 simulated cells), post hoc
extra += [(f"pretrained_{bb}", n_files_list, seeds, 500, (128, 4, 4), "05h_finetune_scaling") for bb in ["c500", "c1000", "c5000", "c10000"]]
groups += [(f"zero_shot_{bb}", -1, -1, lambda bb=bb: filter_from(f"results/04d_pretrain_scaling/{bb}/backbone.pt"),
            pool_circuits) for bb in ["c500", "c1000", "c5000", "c10000"] if Path(f"results/04d_pretrain_scaling/{bb}/backbone.pt").exists()]
# 05r: 05's fine-tunes repeated on the MI300X, to measure the effect of hardware
extra += [("pretrained_mi300x", n_files_list, seeds, 500, (128, 4, 4), "05r_mi300x_repro"),
          ("scratch_mi300x", n_files_list, seeds, 1500, (128, 4, 4), "05r_mi300x_repro")]
if Path("results/04c_pretrain_large/backbone.pt").exists():
    groups.append(("zero_shot_large", -1, -1, lambda: filter_from("results/04c_pretrain_large/backbone.pt"), pool_circuits))
# 05i: 04e's multi-chemistry backbones, post hoc
MULTICHEM = ["multichem", "multichem_no_nca"]
extra += [(f"pretrained_{bb}", n_files_list, seeds, 500, (128, 4, 4), "05i_finetune_multichem") for bb in MULTICHEM]
groups += [(f"zero_shot_{bb}", -1, -1, lambda bb=bb: filter_from(f"results/04e_pretrain_multichem/{bb}/backbone.pt"),
            pool_circuits) for bb in MULTICHEM if Path(f"results/04e_pretrain_multichem/{bb}/backbone.pt").exists()]
# 05k: outside-review controls, post hoc: two more 2000-cell seeds and the centred-prior NMC811 backbone
CONTROLS = ["large_s1", "large_s2", "centered"]
extra += [(f"pretrained_{bb}", n_files_list, seeds, 500, (128, 4, 4), "05k_finetune_controls") for bb in CONTROLS]
groups += [(f"zero_shot_{bb}", -1, -1, lambda bb=bb: filter_from(f"results/04g_pretrain_controls/{bb}/backbone.pt"),
            pool_circuits) for bb in CONTROLS if Path(f"results/04g_pretrain_controls/{bb}/backbone.pt").exists()]
for method, counts, extra_seeds, steps, size, folder in extra:
    for n_files in counts:
        for seed in extra_seeds:
            files = pool if n_files == len(pool) else [
                pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            path = Path(f"results/{folder}/hg2/n{n_files}_seed{seed}_{method}/checkpoint.pt")
            groups.append((method, n_files, seed, (lambda p=path, z=size: filter_from(p, "model", z))
                           if finished(path, steps) else None, train.hg2_circuits(files)))

# 05d: ablations, each changing one part of the model (built as in 05d), from scratch at 8 and 48
ablations = {"linear": lambda: SocFilter(TokenMeans(), 3, 0.002, "linear", False),
             "no_encoder": lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False),
             "gru_encoder": lambda: SocFilter(GRUEncoder(256, 2), 256, 0.002, "gru", False),
             "open_loop": lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False, feedback=False, eps_max=0.25)}


def ablation_from(path, build):
    model = build().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    return lambda run, start, soc0: train.model_on_file(model, run, start, soc0, device)


for name, build in ablations.items():
    for n_files in [8, len(pool)]:
        for seed in [0, 1, 2]:
            files = pool if n_files == len(pool) else [
                pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            path = Path(f"results/05d_ablations/hg2/n{n_files}_seed{seed}_{name}/checkpoint.pt")
            groups.append((f"abl_{name}", n_files, seed, (lambda p=path, b=build: ablation_from(p, b))
                           if finished(path, 1500) else None, train.hg2_circuits(files)))

# ---------------------------------------------------------------- score

# 05j: the small models pretrained (04f) and fine-tuned, and the GRU head from scratch, 1/2/4/8 files
small_models = {"scratch_gru_head": (lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False), 1500),
                "pretrained_gru_head": (lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False), 500),
                "pretrained_small_tf": (lambda: SocFilter(Encoder(32, 1, 2), 32, 0.002, "gru", False), 500)}
small_folder = {"scratch_gru_head": "05j_small_models", "pretrained_gru_head": "05j_small_models",
                "pretrained_small_tf": "05j_small_models", "pretrained_gru_head_lr1e4": "05k_finetune_controls",
                "pretrained_small_tf_lr1e4": "05k_finetune_controls"}  # 05k: the same at the big model's 1e-4
small_models["pretrained_gru_head_lr1e4"] = small_models["pretrained_gru_head"]
small_models["pretrained_small_tf_lr1e4"] = small_models["pretrained_small_tf"]
for name, (build, steps) in small_models.items():
    for n_files in n_files_list:
        for seed in seeds:
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            path = Path(f"results/{small_folder[name]}/hg2/n{n_files}_seed{seed}_{name}/checkpoint.pt")
            groups.append((name, n_files, seed, (lambda p=path, b=build: ablation_from(p, b))
                           if finished(path, steps) else None, train.hg2_circuits(files)))


def backbone_from(path, build):
    model = build().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return lambda run, start, soc0: train.model_on_file(model, run, start, soc0, device)


for name in ["gru_head", "small_tf"]:
    path = Path(f"results/04f_pretrain_small/{name}/backbone.pt")
    if path.exists():
        groups.append((f"zero_shot_{name}", -1, -1,
                       lambda p=path, b=small_models[f"pretrained_{name}"][0]: backbone_from(p, b), pool_circuits))

# 04h/05l: two more pretraining seeds of the GRU head, fine-tuned as 05j (post hoc, after outside
# feedback on the paper)
for bb in [1, 2, "0r"]:  # 0r: 04f's seed rerun on the rebuilt simulated set
    name = f"pretrained_gru_head_s{bb}"
    for n_files in n_files_list:
        for seed in seeds:
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            path = Path(f"results/05l_gru_seeds/hg2/n{n_files}_seed{seed}_{name}/checkpoint.pt")
            groups.append((name, n_files, seed, (lambda p=path: ablation_from(p, small_models["pretrained_gru_head"][0]))
                           if finished(path, 500) else None, train.hg2_circuits(files)))
    path = Path(f"results/04h_pretrain_gru_seeds/seed{str(bb).rstrip('r')}/backbone.pt")
    if path.exists():
        groups.append((f"zero_shot_gru_head_s{bb}", -1, -1,
                       lambda p=path: backbone_from(p, small_models["pretrained_gru_head"][0]), pool_circuits))

results_path = OUT / "results.csv"
results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
done = set() if results.empty else set(zip(results.method, results.n_files, results.seed))
missing = []
for method, n_files, seed, make, circuit_at in groups:
    if (method, n_files, seed) in done:
        continue
    if make is None:
        missing.append(f"{method} n{n_files} seed{seed}")
        continue
    t0 = time.time()
    res = score(make(), circuit_at).assign(method=method, n_files=n_files, seed=seed)
    results = pd.concat([results, res], ignore_index=True)
    results.to_csv(results_path, index=False)
    c = res[(res.condition == "corrupted") & (res.soc0_offset == 0)]
    print(f"{method:16s} n{n_files:3d} seed {seed:2d}: corrupted RMSE {c.rmse.mean() * 100:.2f}%, "
          f"clean {res[res.condition == 'clean'].rmse.mean() * 100:.2f}%  ({time.time() - t0:.0f} s)")
if missing:
    print(f"\nNot scored yet, weights missing or unfinished: {', '.join(missing)}")

# ---------------------------------------------------------------- voltage-sensor offset

# A fixed voltage offset is the one sensor error the main conditions leave out, and it hurts
# methods that lean on voltage. Usual errors plus +5 or -5 mV, scored for every method with
# no files, 8 files or all files.
offset_inputs = [(clean, cond, [0.0, -0.2, 0.2], {**run, "V": run["V"] + dv})
                 for clean in test for cond, dv in V_OFFSETS
                 for run in [data.corrupt_inputs(clean, data.test_rng(clean))]]
# Two more corruption draws per test file (new offsets, gains, noise), so the main result
# doesn't rest on one draw of sensor errors per file. Same file and draw, same errors for all.
offset_inputs += [(clean, f"corruption_draw_{k}", [0.0, -0.2, 0.2],
                   data.corrupt_inputs(clean, np.random.default_rng([zlib.crc32(clean["name"].encode()), k])))
                  for clean in test for k in [2, 3]]
offset_path = OUT / "voltage_offset.csv"
offsets = pd.read_csv(offset_path) if offset_path.exists() else pd.DataFrame()
done = set() if offsets.empty else set(zip(offsets.method, offsets.n_files, offsets.seed))
for method, n_files, seed, make, circuit_at in groups:
    if n_files not in (-1, 8, len(pool)) or make is None or (method, n_files, seed) in done:
        continue
    res = score(make(), circuit_at, offset_inputs).assign(method=method, n_files=n_files, seed=seed)
    offsets = pd.concat([offsets, res], ignore_index=True)
    offsets.to_csv(offset_path, index=False)
    print(f"offset {method:16s} n{n_files:3d} seed {seed:2d}: RMSE after 20 min {res.rmse_settled.mean() * 100:.2f}%")

# ---------------------------------------------------------------- one OCV table

# Every method above uses the C/20 OCV table of the file's chamber temperature, including the
# held-out 0 °C (the model through its head inputs, the EKFs through their voltage model).
# Here every method gets only the 25 °C table at test time, as on the Panasonic cell. Circuits
# and fine-tuned weights are unchanged, so this is a test-time mismatch, the same for all.
ocv_tables = {25: data.hg2_ocv_tables()[25]}  # the EKF closures read this global when called
ocv25_inputs = [(clean, "corrupted", [0.0, -0.2, 0.2], {**data.corrupt_inputs(clean, data.test_rng(clean)),
                                                        "ocv_v": ocv_tables[25]})
                for clean in test]
ocv25_path = OUT / "ocv_25c_only.csv"
ocv25 = pd.read_csv(ocv25_path) if ocv25_path.exists() else pd.DataFrame()
done = set() if ocv25.empty else set(zip(ocv25.method, ocv25.n_files, ocv25.seed))
for method, n_files, seed, make, circuit_at in groups:
    if n_files not in (-1, 8, len(pool)) or make is None or (method, n_files, seed) in done:
        continue
    res = score(make(), circuit_at, ocv25_inputs).assign(method=method, n_files=n_files, seed=seed)
    ocv25 = pd.concat([ocv25, res], ignore_index=True)
    ocv25.to_csv(ocv25_path, index=False)
    print(f"25 °C OCV {method:16s} n{n_files:3d} seed {seed:2d}: RMSE after 20 min {res.rmse_settled.mean() * 100:.2f}%")
