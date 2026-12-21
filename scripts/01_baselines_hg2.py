# Experiment 0: coulomb counting and EKF baselines on HG2, clean and with production-BMS
# sensor errors, from the right and from a wrong starting SoC.
# Gate: coulomb counting on clean data under 1% RMSE; EKF errors in a believable range.
# Run from the repo root: python scripts/01_baselines_hg2.py
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so soc_observer imports from the repo root
from soc_observer import data, ecm
from soc_observer.metrics import soc_metrics

OUT = Path("results/01_baselines_hg2")
OUT.mkdir(parents=True, exist_ok=True)

config = {
    # Every run is scored from the first second at or below this SoC. That leaves at least
    # 11.5 minutes of history in every file, which the learned models will need.
    "start_soc": 0.8,
    "soc0_offsets": [0.0, -0.2, 0.2],
    # EKF noise is tuned on corrupted pool runs of these profiles, from a wrong start
    "tuning_profiles": ["UDDS", "Mixed1"],
    "tuning_offsets": [-0.2, 0.2],
    "q_soc": [1e-10, 1e-8, 1e-6],
    "q_bias": [0.0, 1e-10, 1e-8],
    # the circuit model misses drive-cycle voltage by 25-95 mV, so r_v has to cover that
    "r_v": [1e-3, 1e-2, 1e-1, 1.0, 10.0],
}

# ---------------------------------------------------------------- data

runs = data.hg2_drive_runs()
ARRAYS = ["t", "V", "I", "T", "soc"]
windows = []
for run in runs:
    start = int(np.argmax(run["soc"] <= config["start_soc"]))
    windows.append({**run, **{k: run[k][start:] for k in ARRAYS}, "start_s": start})

summary = pd.DataFrame([
    {"ambient_c": w["ambient_c"], "test": data.is_test(w), "hours_scored": len(w["t"]) / 3600} for w in windows
]).groupby(["ambient_c", "test"]).agg(files=("hours_scored", "size"), hours_scored=("hours_scored", "sum"))
print(summary.round(1), "\n")

# ---------------------------------------------------------------- circuit model per temperature

# Fit on each temperature's training drive files, the same data the learned models get.
# Fitting on the HPPC tests instead gave about twice the voltage error on drive cycles:
# the pulses see more resistance than sustained driving on a warmed-up cell. The held-out
# temperature has no training files, so it's interpolated from its neighbours.
fitted = {}
for ambient in sorted(data.TEMPS.values()):
    pool = [r for r in runs if r["ambient_c"] == ambient and not data.is_test(r)]
    if pool:
        fitted[ambient] = ecm.fit_ecm(pool)
models = {ambient: ecm.ecm_at(fitted, ambient) for ambient in sorted(data.TEMPS.values())}
for ambient, m in models.items():
    drive_rmse = np.mean([ecm.ecm_voltage_rmse(w, m) for w in windows if w["ambient_c"] == ambient])
    source = "fitted" if ambient in fitted else "interpolated"
    print(f"{ambient:4d} °C  R0 {m['r0'] * 1000:6.1f} mΩ  R1 {m['r1'] * 1000:6.1f} mΩ  tau {m['tau']:6.1f} s"
          f"  drive-cycle voltage error {drive_rmse * 1000:5.1f} mV  ({source})")
pd.DataFrame(models).T.to_csv(OUT / "ecm_params.csv")
print()

# ---------------------------------------------------------------- tune the EKF

corrupted = {w["name"]: data.corrupt_inputs(w, data.test_rng(w)) for w in windows}
tune_runs = [corrupted[w["name"]] for w in windows
             if not data.is_test(w) and w["profile"] in config["tuning_profiles"]]
print(f"Tuning EKF noise on {len(tune_runs)} corrupted pool runs")

tuning = []
for q_soc in config["q_soc"]:
    for q_bias in config["q_bias"]:
        for r_v in config["r_v"]:
            t0 = time.time()
            rmses = []
            for run in tune_runs:
                for off in config["tuning_offsets"]:
                    soc0 = float(np.clip(run["soc"][0] + off, 0, 1))
                    est = ecm.run_ekf(run, soc0, models[run["ambient_c"]], q_soc, q_bias, r_v)
                    rmses.append(soc_metrics(est, run["soc"])["rmse"])
            tuning.append({"q_soc": q_soc, "q_bias": q_bias, "r_v": r_v, "rmse": np.mean(rmses)})
            print(f"  q_soc {q_soc:.0e}  q_bias {q_bias:.0e}  r_v {r_v:.0e}  RMSE {np.mean(rmses) * 100:5.2f}%"
                  f"  ({time.time() - t0:.0f} s)")
            pd.DataFrame(tuning).to_csv(OUT / "ekf_tuning.csv", index=False)

best = min(tuning, key=lambda r: r["rmse"])
ekf_noise = {k: best[k] for k in ["q_soc", "q_bias", "r_v"]}
print("Best EKF noise:", ekf_noise, "\n")

# ---------------------------------------------------------------- evaluate

rows = []
for w in windows:
    line = []
    for condition, run in [("clean", w), ("corrupted", corrupted[w["name"]])]:
        for off in config["soc0_offsets"]:
            soc0 = float(np.clip(run["soc"][0] + off, 0, 1))
            for method in ["cc", "ekf"]:
                if method == "cc":
                    est = ecm.coulomb_count(run, soc0)
                else:
                    est = ecm.run_ekf(run, soc0, models[run["ambient_c"]], **ekf_noise)
                m = soc_metrics(est, run["soc"])
                # the same errors in per-temperature usable-capacity units, as in published HG2 results
                scale = data.Q_REF_AH / w["q_usable"]
                rows.append({"name": w["name"], "ambient_c": w["ambient_c"], "profile": w["profile"],
                             "test": data.is_test(w), "condition": condition, "soc0_offset": off,
                             "method": method, **m,
                             "rmse_usable": m["rmse"] * scale, "max_err_usable": m["max_err"] * scale})
                if off == 0.0 or off == -0.2:
                    line.append(f"{method}{'' if off == 0 else '-'} {m['rmse'] * 100:5.2f}")
    print(f"{w['name']:16} clean: {'  '.join(line[:4])}   corrupted: {'  '.join(line[4:])}")
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

results = pd.DataFrame(rows)

# ---------------------------------------------------------------- summary

pct = lambda s: (s * 100).round(2)
print("\nRMSE (%) by temperature, correct start")
t = results[results.soc0_offset == 0].pivot_table(index="ambient_c", columns=["condition", "method"], values="rmse")
print(pct(t))

print("\nWrong start (±20%): RMSE, max error after 20 min (%), median convergence time (min)")
wrong = results[results.soc0_offset != 0]
t = wrong.groupby(["condition", "method", "ambient_c"]).agg(
    rmse=("rmse", "mean"), max_err_settled=("max_err_settled", "max"),
    conv_min=("conv_time_s", lambda s: s.median() / 60), never_converged=("conv_time_s", lambda s: s.isna().sum()))
t[["rmse", "max_err_settled"]] *= 100
print(t.round(2))

print("\nTest split only (0 °C and US06), corrupted inputs")
t = results[results.test & (results.condition == "corrupted")].groupby(["soc0_offset", "method"]).agg(
    rmse=("rmse", "mean"), max_err=("max_err", "max"), max_err_settled=("max_err_settled", "max"),
    rmse_usable=("rmse_usable", "mean"))
print(pct(t))

cc_clean = results[(results.method == "cc") & (results.condition == "clean") & (results.soc0_offset == 0)]
print(f"\nGate: worst clean coulomb-counting RMSE {cc_clean.rmse.max() * 100:.3f}% (needs < 1%)")

# ---------------------------------------------------------------- plot

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharey=True)
for ax, name in zip(axes, ["25degC_UDDS", "n20degC_UDDS"]):
    run = corrupted[name]
    soc0 = run["soc"][0] - 0.2
    hours = run["t"] / 3600
    ax.plot(hours, run["soc"], "k", label="reference")
    ax.plot(hours, ecm.coulomb_count(run, soc0), label="coulomb counting")
    ax.plot(hours, ecm.run_ekf(run, soc0, models[run["ambient_c"]], **ekf_noise), label="EKF")
    ax.set_title(f"{name}, corrupted inputs, started 20% low")
    ax.set_ylabel("SoC")
axes[-1].set_xlabel("hours since the start of the file (scoring starts at 80% SoC)")
axes[0].legend()
fig.tight_layout()
fig.savefig(OUT / "example_traces.png", dpi=120)
print(f"\nSaved results, tuning, circuit parameters and a plot to {OUT}")
