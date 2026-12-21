# Second cell, part 3: score everything on the Panasonic test files once, as frozen in
# panasonic-preregistration.md. 09's scoring, on this cell:
#   conditions clean, corrupted (starts 0 and ±20%), noise ×0.5 and ×2; RMSE after 20 minutes;
#   per-draw and all-pool EKFs, fixed and temperature-scheduled (one OCV table, so the schedule
#   moves the circuit only); zero-shot randomized (04) and fixed-cell (08) backbones.
# Then the long-horizon test on the two 23 and 27 hour files (corrupted, starts 0 and ±20%,
# scored only on logged seconds). Those run on the CPU: the attention mask for a 27-hour file
# would not fit on the laptop GPU.
# Added before any test scoring, after outside review (see Deviations in the pre-registration):
# pretrained fine-tuned on all 33 files (05c, deviation 9),
# ekf_v2 (01b), fnn_v2 (07b), scratch on all 33 files and a small scratch model (05b), a ±5 mV
# voltage-offset check, and on the long files a start at 80% SoC (so a +20% start isn't
# clipped at full) plus a second score against aged-capacity labels.
# Run from the repo root after 11, 12, 01b, 04b, 05b, 05c, 05f and 07b: python scripts/13_panasonic_evaluate.py
# Safe to stop and rerun: the CSVs are rewritten after each group and finished groups are skipped.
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

OUT = Path("results/13_panasonic_evaluate")
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

model_config = {"d_model": 128, "n_layers": 4, "n_heads": 4, "delta_max_per_s": 0.002,
                "head_kind": "gru", "circuit_features": False}
EKF_NOISE = json.loads(Path("results/11_panasonic/ekf_noise.json").read_text())
EKF_V2_NOISE = json.loads(Path("results/01b_ekf_v2/panasonic_noise.json").read_text())
V_OFFSETS = [("v_offset_+5mV", 0.005), ("v_offset_-5mV", -0.005)]
n_files_list = [1, 2, 4, 8]
seeds = [0, 1, 2, 3, 4]
CONDITIONS = [("clean", 0.0, [0.0]), ("corrupted", 1.0, [0.0, -0.2, 0.2]),
              ("noise_x0.5", 0.5, [0.0]), ("noise_x2", 2.0, [0.0])]

# ---------------------------------------------------------------- data

runs = data.pana_drive_runs()
pool = [r for r in runs if not data.pana_is_test(r)]
test = [r for r in runs if data.pana_is_test(r)]
ocv_tables = {25: data.pana_ocv_table()[1]}
inputs = [(clean, cond, offsets, clean if scale == 0 else data.corrupt_inputs(clean, data.test_rng(clean), scale))
          for clean in test for cond, scale, offsets in CONDITIONS]
print(f"{len(test)} test files, {len(pool)} pool files; EKF noise {EKF_NOISE}")


def score(estimate, circuit_at, inputs=inputs):
    rows = []
    for clean, cond, offsets, run in inputs:
        start = int(np.argmax(clean["soc"] <= 0.8))
        run = {**run, "ecm": circuit_at(clean["ambient_c"])}
        for off in offsets:
            soc0 = float(np.clip(clean["soc"][start] + off, 0, 1))
            est = estimate(run, start, soc0)
            ref = clean["soc"][start:start + len(est)]
            res = soc_metrics(est[:len(ref)], ref)
            assert not np.isnan(res["rmse_settled"]), clean["name"]  # every test file has 30+ min scored
            rows.append({"name": clean["name"], "ambient_c": clean["ambient_c"], "profile": clean["profile"],
                         "condition": cond, "soc0_offset": off, **res})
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


def filter_from(path, key=None, dev=device, size=(128, 4, 4)):
    d, layers, heads = size
    model = SocFilter(Encoder(d, layers, heads), d, model_config["delta_max_per_s"], model_config["head_kind"],
                      model_config["circuit_features"]).to(dev)
    state = torch.load(path, map_location=dev, weights_only=False)
    model.load_state_dict(state[key] if key else state)
    return lambda run, start, soc0: train.model_on_file(model, run, start, soc0, dev)


def fnn_from(path):
    saved = torch.load(path, weights_only=False)
    net = nn.Sequential(nn.Linear(5, 55), nn.Tanh(), nn.Linear(55, 55), nn.LeakyReLU(0.3), nn.Linear(55, 1))
    net.load_state_dict(saved["net"])
    net.eval()
    w = 500  # 12's trailing-mean window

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


def draw(seed, n_files):
    return [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]


# ---------------------------------------------------------------- test files

pool_circuits = train.hg2_circuits(pool)
groups = [("cc", -1, -1, lambda: cc, pool_circuits),
          ("ekf_pool", -1, -1, lambda: ekf, pool_circuits),
          ("ekf_tsched_pool", -1, -1, lambda: ekf_tsched(pool_circuits), pool_circuits),
          ("ekf_v2_pool", -1, -1, lambda: ekf_v2(train.cell_temp_circuits(pool)), pool_circuits),
          ("zero_shot", -1, -1, lambda: filter_from("results/04_pretrain/backbone.pt"), pool_circuits),
          ("zero_shot_fixed", -1, -1, lambda: filter_from("results/08_fixed_ablation/backbone.pt"), pool_circuits)]
# 01c: 2-RC EKF, post hoc (after the December 19 literature review), on the same draws as the
# 1-RC filters. Reads the global ocv_tables when called, like the other EKFs.
EKF_2RC_PATH = Path("results/01c_ekf_2rc/panasonic_noise.json")
if EKF_2RC_PATH.exists():
    EKF_2RC_NOISE = json.loads(EKF_2RC_PATH.read_text())

    def ekf_2rc(circuit_at):
        return lambda run, start, soc0: ecm.run_ekf_2rc(run, start, soc0, circuit_at, ocv_tables, **EKF_2RC_NOISE)
    groups.append(("ekf_2rc_pool", -1, -1, lambda: ekf_2rc(train.hg2_circuits(pool, ecm.fit_ecm2)), pool_circuits))
    for n_files in n_files_list:
        for seed in seeds:
            files = draw(seed, n_files)
            groups.append(("ekf_2rc", n_files, seed, lambda f=files: ekf_2rc(train.hg2_circuits(f, ecm.fit_ecm2)),
                           train.hg2_circuits(files)))
# 04b: two more pretraining seeds, zero-shot
groups += [(f"zero_shot_bb{bb}", -1, -1, lambda bb=bb: filter_from(f"results/04b_pretrain_seeds/seed{bb}/backbone.pt"),
            pool_circuits) for bb in [1, 2] if Path(f"results/04b_pretrain_seeds/seed{bb}/backbone.pt").exists()]
for n_files in n_files_list:
    for seed in seeds:
        at = train.hg2_circuits(draw(seed, n_files))
        groups.append(("ekf", n_files, seed, lambda: ekf, at))
        groups.append(("ekf_tsched", n_files, seed, lambda at=at: ekf_tsched(at), at))
        groups.append(("ekf_v2", n_files, seed, lambda f=draw(seed, n_files): ekf_v2(train.cell_temp_circuits(f)), at))
        for method, steps in [("pretrained", 500), ("scratch", 1500)]:
            path = Path(f"results/11_panasonic/n{n_files}_seed{seed}_{method}/checkpoint.pt")
            groups.append((method, n_files, seed, (lambda p=path: filter_from(p, "model")) if finished(path, steps) else None, at))
for n_files in n_files_list + [len(pool)]:
    for seed in seeds:
        path = Path(f"results/12_panasonic_fnn/nets/n{n_files}_seed{seed}.pt")
        groups.append(("fnn", n_files, seed, (lambda p=path: fnn_from(p)) if path.exists() else None, pool_circuits))
        path = Path(f"results/07b_fnn_v2/panasonic/nets/n{n_files}_seed{seed}.pt")
        groups.append(("fnn_v2", n_files, seed, (lambda p=path: fnn_from(p)) if path.exists() else None, pool_circuits))
extra = [("scratch", [len(pool)], [0, 1, 2], 1500, (128, 4, 4)), ("scratch_long", [len(pool)], [0], 6000, (128, 4, 4)),
         ("scratch_small", n_files_list + [len(pool)], seeds, 1500, (32, 1, 2))]
extra = [(*e, "05b_more_baselines") for e in extra]
# 05c: the pretrained model fine-tuned on every pool file, the match for scratch on all files
extra += [("pretrained", [len(pool)], [0, 1, 2], 500, (128, 4, 4), "05c_pretrained_all"),
          ("pretrained_long", [len(pool)], [0], 2000, (128, 4, 4), "05c_pretrained_all")]
# 05f: the two extra backbones (04b), fine-tuned as 05 and 11 fine-tuned the first
extra += [(f"pretrained_bb{bb}", n_files_list, seeds, 500, (128, 4, 4), "05f_backbone_seeds") for bb in [1, 2]]
# Post hoc (added on the MI300X droplet after the protocol was frozen; not part of any check):
# 04c's large-data backbone (05g), the head-only fine-tune (05e) and the ablations (05d)
extra += [("pretrained_large", n_files_list, seeds, 500, (128, 4, 4), "05g_finetune_large"),
          ("pretrained_head", n_files_list, seeds, 500, (128, 4, 4), "05e_head_only")]
if Path("results/04c_pretrain_large/backbone.pt").exists():
    groups.append(("zero_shot_large", -1, -1, lambda: filter_from("results/04c_pretrain_large/backbone.pt"), pool_circuits))
# 05h: 04d's data-scaling backbones (500 to 10,000 simulated cells), post hoc
extra += [(f"pretrained_{bb}", n_files_list, seeds, 500, (128, 4, 4), "05h_finetune_scaling") for bb in ["c500", "c1000", "c5000", "c10000"]]
groups += [(f"zero_shot_{bb}", -1, -1, lambda bb=bb: filter_from(f"results/04d_pretrain_scaling/{bb}/backbone.pt"),
            pool_circuits) for bb in ["c500", "c1000", "c5000", "c10000"] if Path(f"results/04d_pretrain_scaling/{bb}/backbone.pt").exists()]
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
            files = pool if n_files == len(pool) else draw(seed, n_files)
            path = Path(f"results/{folder}/panasonic/n{n_files}_seed{seed}_{method}/checkpoint.pt")
            groups.append((method, n_files, seed, (lambda p=path, z=size: filter_from(p, "model", size=z))
                           if finished(path, steps) else None, train.hg2_circuits(files)))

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
            files = pool if n_files == len(pool) else draw(seed, n_files)
            path = Path(f"results/05d_ablations/panasonic/n{n_files}_seed{seed}_{name}/checkpoint.pt")
            groups.append((f"abl_{name}", n_files, seed, (lambda p=path, b=build: ablation_from(p, b))
                           if finished(path, 1500) else None, train.hg2_circuits(files)))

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
            files = draw(seed, n_files)
            path = Path(f"results/{small_folder[name]}/panasonic/n{n_files}_seed{seed}_{name}/checkpoint.pt")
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
            files = draw(seed, n_files)
            path = Path(f"results/05l_gru_seeds/panasonic/n{n_files}_seed{seed}_{name}/checkpoint.pt")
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
    c = res[res.condition == "corrupted"]
    print(f"{method:16s} n{n_files:3d} seed {seed:2d}: RMSE after 20 min, all starts {c.rmse_settled.mean() * 100:.2f}%  "
          f"({time.time() - t0:.0f} s)")
if missing:
    print(f"\nNot scored, weights missing or unfinished: {', '.join(missing)}")

# ---------------------------------------------------------------- long-horizon files (CPU)

long_runs = [{**r, "corrupted": data.corrupt_inputs(r, data.test_rng(r))} for r in data.pana_long_runs()]
long_groups = [("cc", -1, -1, lambda: cc), ("ekf_pool", -1, -1, lambda: ekf),
               ("ekf_tsched_pool", -1, -1, lambda: ekf_tsched(pool_circuits)),
               ("ekf_v2_pool", -1, -1, lambda: ekf_v2(train.cell_temp_circuits(pool))),
               ("zero_shot", -1, -1, lambda: filter_from("results/04_pretrain/backbone.pt", dev="cpu")),
               ("zero_shot_charge", -1, -1,
                lambda: filter_from("results/06_recharging/backbone_charge/checkpoint.pt", "model", dev="cpu"))]
if EKF_2RC_PATH.exists():
    long_groups.append(("ekf_2rc_pool", -1, -1, lambda: ekf_2rc(train.hg2_circuits(pool, ecm.fit_ecm2))))
for seed in seeds:
    for method, steps in [("pretrained", 500), ("scratch", 1500)]:
        path = Path(f"results/11_panasonic/n8_seed{seed}_{method}/checkpoint.pt")
        if finished(path, steps):
            long_groups.append((method, 8, seed, lambda p=path: filter_from(p, "model", dev="cpu")))
    path = Path(f"results/05b_more_baselines/panasonic/n8_seed{seed}_scratch_small/checkpoint.pt")
    if finished(path, 1500):
        long_groups.append(("scratch_small", 8, seed, lambda p=path: filter_from(p, "model", "cpu", (32, 1, 2))))
    if seed < 3:  # full-pool transformers, pretrained (05c) and scratch (05b)
        for method, path, steps in [("pretrained", f"results/05c_pretrained_all/panasonic/n{len(pool)}_seed{seed}_pretrained/checkpoint.pt", 500),
                                    ("scratch", f"results/05b_more_baselines/panasonic/n{len(pool)}_seed{seed}_scratch/checkpoint.pt", 1500)]:
            if finished(Path(path), steps):
                long_groups.append((method, len(pool), seed, lambda p=path: filter_from(p, "model", dev="cpu")))
    for method, folder in [("fnn", "12_panasonic_fnn/nets"), ("fnn_v2", "07b_fnn_v2/panasonic/nets")]:
        for n_files in [8, len(pool)]:
            path = Path(f"results/{folder}/n{n_files}_seed{seed}.pt")
            if path.exists():
                long_groups.append((method, n_files, seed, lambda p=path: fnn_from(p)))

long_path = OUT / "long.csv"
long = pd.read_csv(long_path) if long_path.exists() else pd.DataFrame()
done = set() if long.empty else set(zip(long.method, long.n_files, long.seed))
for method, n_files, seed, make in long_groups:
    if (method, n_files, seed) in done:
        continue
    t0 = time.time()
    estimate = make()
    rows = []
    for r in long_runs:
        run = {**r["corrupted"], "ecm": pool_circuits(r["ambient_c"])}
        start = int(np.argmax(r["soc"] <= 0.8))  # as for the drive files, so +20% isn't clipped at full
        for off in [0.0, -0.2, 0.2]:
            soc0 = float(np.clip(r["soc"][start] + off, 0, 1))
            est = estimate(run, start, soc0)
            row = {"name": r["name"], "soc0_offset": off, "method": method, "n_files": n_files, "seed": seed}
            for label, suffix in [("soc", ""), ("soc_aged", "_aged")]:
                ref = r[label][start:start + len(est)]
                err = np.abs(est[:len(ref)] - ref)
                seen = r["observed"][start:start + len(ref)]
                settled = seen & (np.arange(len(err)) >= 1200)
                row |= {f"rmse{suffix}": np.sqrt(np.mean(err[seen] ** 2)),
                        f"rmse_settled{suffix}": np.sqrt(np.mean(err[settled] ** 2)),
                        f"max_err_settled{suffix}": err[settled].max()}
            rows.append(row | {"hours_scored": seen.sum() / 3600})
    long = pd.concat([long, pd.DataFrame(rows)], ignore_index=True)
    long.to_csv(long_path, index=False)
    print(f"long {method:16s} n{n_files:2d} seed {seed:2d}: RMSE after 20 min, all starts "
          f"{pd.DataFrame(rows).rmse_settled.mean() * 100:.2f}%  ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------- voltage-sensor offset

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
