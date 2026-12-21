# Why do the scheduled EKFs get worse from 4 to 8 drawn files (1-RC on HG2, 2-RC on Panasonic)?
# For every draw, look at the circuit each test file gets and how well that circuit explains the
# test file's voltage given the true SoC, then line it up with the EKF's scored error from 09/13.
# CPU only, a few minutes. Run from the repo root: python scripts/17_ekf_diagnosis.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train

OUT = Path("results/17_ekf_diagnosis")
OUT.mkdir(parents=True, exist_ok=True)


def voltage_rmse(run, m):
    """Circuit's voltage error on a clean run, given the true SoC (mV)."""
    v = ecm.ocv(run["soc"], run) - m["r0"] * run["I"] - m["r1"] * ecm.rc_current(run["I"], m["tau"])
    if "r2" in m:
        v = v - m["r2"] * ecm.rc_current(run["I"], m["tau2"])
    return float(np.sqrt(np.mean((v - run["V"]) ** 2))) * 1000


def lookup_kind(fitted_temps, t):
    if t in fitted_temps:
        return "fitted"
    if min(fitted_temps) < t < max(fitted_temps):
        return "interpolated"
    return "scaled from nearest"


CELLS = [
    ("HG2", data.hg2_drive_runs(), data.is_test, "results/09_evaluate/results.csv", "ekf_tsched", ecm.fit_ecm),
    ("Panasonic", data.pana_drive_runs(), data.pana_is_test, "results/13_panasonic_evaluate/results.csv", "ekf_2rc", ecm.fit_ecm2),
]
rows = []
for cell, runs, is_test, score_path, method, fit in CELLS:
    pool = [r for r in runs if not is_test(r)]
    test = [r for r in runs if is_test(r)]
    scores = pd.read_csv(score_path)
    scores = scores[(scores.condition == "corrupted") & (scores.method == method)]
    for n_files in [2, 4, 8]:
        for seed in range(5):
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            circuit_at = train.hg2_circuits(files, fit)
            fitted = sorted({r["ambient_c"] for r in files})
            for r in test:
                m = circuit_at(r["ambient_c"])
                t_cell = int(round(float(np.mean(r["T"]))))
                err = scores[(scores.n_files == n_files) & (scores.seed == seed) & (scores.name == r["name"])].rmse_settled.mean()
                rows.append({"cell": cell, "method": method, "n_files": n_files, "seed": seed, "test_file": r["name"],
                             "ambient_c": r["ambient_c"], "profile": r["profile"],
                             "drawn": " ".join(f["name"] for f in files), "fitted_temps": " ".join(map(str, fitted)),
                             "lookup_at_ambient": lookup_kind(fitted, r["ambient_c"]),
                             "lookup_at_cell_temp": lookup_kind(fitted, t_cell),
                             "r0_mohm": m["r0"] * 1000, "r1_mohm": m["r1"] * 1000, "tau_s": m["tau"],
                             "tau2_s": m.get("tau2", np.nan), "circuit_v_rmse_mv": voltage_rmse(r, m),
                             "ekf_rmse_settled": err * 100})
    print(f"{cell} done")
table = pd.DataFrame(rows)
table.to_csv(OUT / "per_test_file.csv", index=False)

# ---------------------------------------------------------------- summaries

for cell in ["HG2", "Panasonic"]:
    t = table[table.cell == cell]
    print(f"\n== {cell} ({t.method.iloc[0]})")
    print("By budget and test group: mean EKF error (%) and circuit voltage error on the test file (mV)")
    t = t.assign(group=np.where(t.ambient_c == 0, "0 C", "US06"))
    print(t.groupby(["n_files", "group"])[["ekf_rmse_settled", "circuit_v_rmse_mv"]].mean().round(2).to_string())
    print("How the circuit at each test file's temperature was obtained:")
    print(t.groupby(["n_files", "lookup_at_ambient"]).agg(files=("ekf_rmse_settled", "size"),
          ekf=("ekf_rmse_settled", "mean"), v_mv=("circuit_v_rmse_mv", "mean")).round(2).to_string())
    print("Correlation of EKF error with circuit voltage error, per test file and draw:",
          round(float(np.corrcoef(t.circuit_v_rmse_mv, t.ekf_rmse_settled)[0, 1]), 2))
    worst = t.sort_values("ekf_rmse_settled", ascending=False).head(8)
    print(worst[["n_files", "seed", "test_file", "fitted_temps", "lookup_at_ambient", "r0_mohm", "r1_mohm",
                 "tau_s", "tau2_s", "circuit_v_rmse_mv", "ekf_rmse_settled"]].round(2).to_string(index=False))
