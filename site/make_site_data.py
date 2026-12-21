# Data for the project page: three example drives run through the 19k network and the EKF, a sample
# of simulated drives, and the paper's result tables. Writes site/results.js as a plain script, so
# the page also opens straight from disk. Needs the lab data, the simulated cells and 05j's checkpoints.
# Run from the repo root after 09, 13 and paper/make_figures.py: python site/make_site_data.py
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics
from soc_observer.model import RawTokens, SocFilter

OUT = Path("site/results.js")
STEP = 10  # seconds between points on the page

# ---------------------------------------------------------------- example drives

hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
ocv_tables = data.hg2_ocv_tables()

# the first one-file draw, the same one Figure 3 of the paper uses
files = [pool[i] for i in np.random.default_rng([0, 1]).choice(len(pool), 1, replace=False)]
circuit_at = train.hg2_circuits(files)
print("real drive used for fine-tuning and calibration:", files[0]["name"], f"{len(files[0]['V']) / 3600:.2f} h")

nets = {}
for key, name in [("finetuned", "pretrained_gru_head"), ("scratch", "scratch_gru_head")]:
    nets[key] = SocFilter(RawTokens(), 30, 0.002, "gru", False)
    path = f"results/05j_small_models/hg2/n1_seed0_{name}/checkpoint.pt"
    nets[key].load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])

paper = pd.read_csv("results/09_evaluate/results.csv")
paper = paper[(paper.condition == "corrupted") & (paper.seed == 0) & (paper.n_files == 1) & np.isclose(paper.soc0_offset, 0.2)]
PAPER_NAME = {"finetuned": "pretrained_gru_head", "scratch": "scratch_gru_head", "ekf": "ekf_tsched"}

examples = []
for name in ["0degC_HWFET", "0degC_UDDS", "n20degC_US06"]:
    clean = next(r for r in hg2 if r["name"] == name)
    run = data.corrupt_inputs(clean, data.test_rng(clean))
    run = {**run, "ecm": circuit_at(clean["ambient_c"])}
    start = int(np.argmax(clean["soc"] <= 0.8))
    truth = clean["soc"][start:]
    soc0 = float(np.clip(truth[0] + 0.2, 0, 1))
    tail = {k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
    schedule = ecm.temperature_schedule(run["T"][start:], circuit_at, ocv_tables)
    est = {k: train.model_on_file(net, run, start, soc0, "cpu") for k, net in nets.items()}
    est["ekf"] = ecm.run_ekf(tail, soc0, schedule[0][0], q_soc=1e-10, q_bias=0.0, r_v=1.0, schedule=schedule)
    row = {"name": name, "minutes": len(truth) / 60, "soc": np.round(truth[::STEP] * 100, 2).tolist(), "est": {}, "rmse": {}}
    for k, e in est.items():
        n = min(len(e), len(truth))
        row["est"][k] = np.round(np.asarray(e)[:n:STEP] * 100, 2).tolist()
        row["rmse"][k] = round(float(soc_metrics(e[:n], truth[:n])["rmse_settled"]) * 100, 3)
        scored = paper[(paper.name == name) & (paper.method == PAPER_NAME[k])].rmse_settled.item() * 100
        print(f"{name} {k}: here {row['rmse'][k]:.2f}%, results.csv {scored:.2f}%")
    examples.append(row)

# why the observer needs both halves: 0degC_US06 by counting current alone and by voltage alone
clean = next(r for r in hg2 if r["name"] == "0degC_US06")
run = data.corrupt_inputs(clean, data.test_rng(clean))
start = int(np.argmax(clean["soc"] <= 0.8))
truth = clean["soc"][start:]
tail = {k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
count = ecm.coulomb_count(tail, float(min(truth[0] + 0.2, 1)))
n = len(truth) // STEP
v = tail["V"][:n * STEP].reshape(n, STEP).mean(1)
table = np.maximum.accumulate(ocv_tables[0])
why = {"minutes": len(truth) / 60, "soc": np.round(truth[::STEP] * 100, 2).tolist(),
       "count": np.round(np.asarray(count)[::STEP] * 100, 2).tolist(),
       "voltage": np.round(np.interp(v, table, np.linspace(0, 100, len(table))), 2).tolist()}

# ---------------------------------------------------------------- simulated and real voltage traces

# one drive each from 96 simulated cells, evenly spread over the 2000, as voltage every 30 s
sim = []
for i in np.linspace(0, 1999, 96).astype(int):
    d = np.load(f"data/sim/large/cell_{i:05d}.npz")
    meta = json.loads(str(d["meta"]))
    if not meta["runs"]:
        continue
    j = int(np.argmax([len(d[f"{j}_V"]) for j in range(len(meta["runs"]))]))
    sim.append({"t": round(float(meta["runs"][j]["ambient_c"])), "v": np.round(d[f"{j}_V"][::30], 2).tolist()})
sim.sort(key=lambda r: r["t"])
real = np.round(files[0]["V"][::30], 2).tolist()

# ---------------------------------------------------------------- result tables

curve = pd.read_csv("paper/figures/curve.csv")

# the pretrained networks before any fine-tuning, averaged over three pretraining seeds as in the paper
rng = np.random.default_rng(0)
for cell, folder in [("HG2", "09_evaluate"), ("Panasonic", "13_panasonic_evaluate")]:
    d = pd.read_csv(f"results/{folder}/results.csv")
    d = d[d.condition == "corrupted"]
    for key, base in [("pretrained", "zero_shot_large"), ("gru_head", "zero_shot_gru_head")]:
        x = d[d.method.isin([base, f"{base}_s1", f"{base}_s2"])]
        assert x.method.nunique() == 3, (cell, key, x.method.unique())
        per_file = x.groupby("name").rmse_settled.mean().to_numpy() * 100
        lo, hi = np.percentile(rng.choice(per_file, (4000, len(per_file))).mean(1), [2.5, 97.5])
        curve.loc[len(curve)] = {"cell": cell, "method": key, "n_files": 0, "mean": per_file.mean(), "lo": lo, "hi": hi}
        print(f"{cell} {key} before fine-tuning: {per_file.mean():.2f}%")

# fine-tuned network minus the best EKF at each budget, in points: mean, low, high. Printed by
# paper/check_numbers.py under "Intervals with pretraining seeds resampled".
vs_ekf = {"HG2": {"835k": [[-4.13, -12.96, 0.74], [0.38, -0.52, 1.29], [-0.44, -1.14, 0.20], [-0.73, -1.32, -0.17]],
                  "19k": [[-5.13, -13.30, -0.69], [0.08, -0.68, 0.82], [-0.17, -0.78, 0.31], [-0.25, -0.86, 0.34]]},
          "Panasonic": {"835k": [[0.93, -1.04, 3.68], [-0.16, -1.18, 0.89], [-0.38, -1.12, 0.49], [-1.92, -4.30, -0.61]],
                        "19k": [[-1.75, -4.35, 0.50], [0.43, -1.61, 2.94], [0.21, -0.72, 1.19], [-0.67, -2.97, 0.72]]}}

results = {"examples": examples, "why": why, "sim": sim, "real": real, "curve": curve.round(5).to_dict("records"), "vs_ekf": vs_ekf}
OUT.write_text(f"window.RESULTS = {json.dumps(results, separators=(',', ':'))};\n", encoding="utf-8")
print(f"{OUT}: {OUT.stat().st_size / 1e6:.2f} MB")
