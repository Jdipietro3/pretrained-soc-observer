# A fairer EKF for 06's real recharge sequences. 06 gave the EKF one circuit and OCV table,
# for the chamber temperature, but HG2 charges at 25 °C, so in the cold and hot sessions its
# resistance was wrong for the whole charge. Here it follows the measured cell temperature
# each second (circuits fit on the pool files, OCV tables from each temperature's C/20 test),
# as a production BMS would with look-up tables. Adds rows to 06's hg2_recharge.csv as
# method "ekf_tsched" and prints the comparison. CPU only, a few minutes.
# Run from the repo root after 06: python scripts/06b_recharge_ekf.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics

OUT = Path("results/06_recharging")
EKF_NOISE = {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}
START = 600  # as in 06

hg2 = data.hg2_drive_runs()
circuit_at = train.hg2_circuits([r for r in hg2 if not data.is_test(r)])
ocv_tables = data.hg2_ocv_tables()
seqs = data.hg2_recharge_runs()

rows = []
for clean in seqs:
    for condition, run in [("clean", clean), ("corrupted", data.corrupt_inputs(clean, data.test_rng(clean)))]:
        tail = {"V": run["V"][START:], "I": run["I"][START:], "q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
        schedule = ecm.temperature_schedule(run["T"][START:], circuit_at, ocv_tables)
        for off in [0.0, -0.2, 0.2]:
            soc0 = float(np.clip(clean["soc"][START] + off, 0, 1))
            e = ecm.run_ekf(tail, soc0, schedule[0][0], **EKF_NOISE, schedule=schedule)
            ref = clean["soc"][START:START + len(e)]
            phase = clean["phase"][START:START + len(e)]
            err = np.abs(e - ref)
            end_charge = np.where(phase == 1)[0][-1]
            rows.append({"name": clean["name"], "ambient_c": clean["ambient_c"], "condition": condition,
                         "soc0_offset": off, "method": "ekf_tsched", **soc_metrics(e, ref),
                         "rmse_drive_before": np.sqrt(np.mean(err[phase == 0] ** 2)),
                         "rmse_charge": np.sqrt(np.mean(err[phase == 1] ** 2)),
                         "rmse_drive_after": np.sqrt(np.mean(err[phase == 2] ** 2)),
                         "err_end_of_charge": e[end_charge] - ref[end_charge]})

real = pd.read_csv(OUT / "hg2_recharge.csv")
real = pd.concat([real[real.method != "ekf_tsched"], pd.DataFrame(rows)], ignore_index=True)
real.to_csv(OUT / "hg2_recharge.csv", index=False)

corr = real[real.condition == "corrupted"]
cols = ["rmse", "rmse_settled", "max_err_settled", "rmse_drive_before", "rmse_charge", "rmse_drive_after"]
summary = corr.groupby("method")[[c for c in cols if c in corr]].mean() * 100
summary["mean |error| at end of charge"] = corr.groupby("method").err_end_of_charge.apply(lambda s: s.abs().mean()) * 100
print("Real HG2 drive, recharge, drive sequences, corrupted inputs, all starts (%)")
print(summary.round(2).to_string())
print("\nBy ambient temperature, RMSE (%)")
print((corr.pivot_table(index="ambient_c", columns="method", values="rmse") * 100).round(2).to_string())
