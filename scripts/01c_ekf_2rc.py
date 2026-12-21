# A 2-RC EKF baseline, added after the literature review (December 19, literature-review.md):
# the battery-control literature treats a 1-RC model as weak at 0 °C and on aggressive cycles,
# and a reviewer would expect a 2-RC filter as the model-based baseline.
#
# Built on the best 1-RC filter on both test sets, ekf_tsched: circuits fitted per chamber
# temperature (Arrhenius between them), scheduled on the measured temperature each second, one
# OCV table per temperature on HG2 and one 25 °C table on Panasonic. Differences, all in
# ecm.run_ekf_2rc and ecm.fit_ecm2:
#   a fast RC branch (tau 1 to 60 s) and a slow one (60 to 3000 s) instead of one;
#   four states (SoC, two RC voltages, current bias);
#   RC voltages start from the current history before scoring starts;
#   noise tuned on the headline metric (RMSE after 20 minutes, starts 0 and ±20%), as in 01b.
# Tuned on pool files only, same profiles as 01b, circuits from all pool files.
# CPU, about 25 minutes per cell on 6 processes.
# Run from the repo root: python scripts/01c_ekf_2rc.py
# Safe to stop and rerun: each cell's tuning CSV is resumed.
import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics

OUT = Path("results/01c_ekf_2rc")
config = {
    "q_soc": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
    "q_bias": [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
    "r_v": [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],  # V², absolute as in ekf_tsched
    "offsets": [0.0, -0.2, 0.2],
    "processes": 6,
}
CELLS = {
    "hg2": {"runs": data.hg2_drive_runs, "is_test": data.is_test, "profiles": ["UDDS", "Mixed1"],
            "ocv_tables": lambda: {a: data.hg2_ocv_table(n, data.hg2_ocv_table("25degC")[1])[1]
                                   for n, a in data.TEMPS.items()}},
    "panasonic": {"runs": data.pana_drive_runs, "is_test": data.pana_is_test, "profiles": ["UDDS", "Cycle_1"],
                  "ocv_tables": lambda: {25: data.pana_ocv_table()[1]}},
}
work = {}  # filled once per worker process (Windows starts workers fresh, so nothing is inherited)


def setup(cell):
    spec = CELLS[cell]
    pool = [r for r in spec["runs"]() if not spec["is_test"](r)]
    work["circuit_at"] = train.hg2_circuits(pool, ecm.fit_ecm2)
    work["ocv_tables"] = spec["ocv_tables"]()
    work["runs"] = [(data.corrupt_inputs(r, data.test_rng(r)), int(np.argmax(r["soc"] <= 0.8)))
                    for r in pool if r["profile"] in spec["profiles"]]


def score(noise):
    q_soc, q_bias, r_v = noise
    errs = []
    for run, start in work["runs"]:
        for off in config["offsets"]:
            soc0 = float(np.clip(run["soc"][start] + off, 0, 1))
            est = ecm.run_ekf_2rc(run, start, soc0, work["circuit_at"], work["ocv_tables"], q_soc, q_bias, r_v)
            errs.append(soc_metrics(est, run["soc"][start:start + len(est)])["rmse_settled"])
    return {"q_soc": q_soc, "q_bias": q_bias, "r_v": r_v, "rmse_settled": float(np.mean(errs))}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for cell, spec in CELLS.items():
        noise_path = OUT / f"{cell}_noise.json"
        if noise_path.exists():
            print(f"{cell}: {json.loads(noise_path.read_text())}")
            continue
        setup(cell)
        print(f"{cell}: tuning on {len(work['runs'])} corrupted pool runs")
        pool = [r for r in spec["runs"]() if not spec["is_test"](r)]
        circuits = pd.DataFrame([{"ambient_c": a} | ecm.fit_ecm2([r for r in pool if r["ambient_c"] == a])
                                 for a in sorted({r["ambient_c"] for r in pool})])
        circuits.to_csv(OUT / f"{cell}_circuits.csv", index=False)
        print(circuits.round(4).to_string(index=False))

        path = OUT / f"{cell}_tuning.csv"
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        done = {(r["q_soc"], r["q_bias"], r["r_v"]) for r in rows}
        todo = [n for n in product(config["q_soc"], config["q_bias"], config["r_v"]) if n not in done]
        with Pool(config["processes"], initializer=setup, initargs=(cell,)) as p:
            for k, row in enumerate(p.imap_unordered(score, todo), 1):
                rows.append(row)
                if k % 20 == 0 or k == len(todo):
                    pd.DataFrame(rows).to_csv(path, index=False)
                    print(f"  {k}/{len(todo)}, best so far {min(r['rmse_settled'] for r in rows) * 100:.2f}%")
        best = min(rows, key=lambda r: r["rmse_settled"])
        edges = [k for k in ["q_soc", "q_bias", "r_v"]
                 if best[k] in (config[k][0], config[k][-1]) and not (k == "q_bias" and best[k] == 0.0)]
        noise_path.write_text(json.dumps({k: best[k] for k in ["q_soc", "q_bias", "r_v"]}))
        print(f"{cell}: best {best}  (on a grid edge: {edges or 'none'})")
