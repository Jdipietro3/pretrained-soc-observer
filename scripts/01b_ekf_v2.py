# A stronger EKF baseline, added after two outside reviews (Gemini, December 18) found the
# first one handicapped. Changes from 01's EKF, all in ecm.run_ekf_v2:
#   circuit, OCV table and measurement noise follow the measured cell temperature, with the
#   circuits keyed by mean cell temperature rather than chamber temperature;
#   measurement noise r_v is a multiplier on each circuit's own squared fit error, so it
#   trusts voltage less in the cold where the circuit model is worse;
#   the RC voltage starts from the current history instead of from rest;
#   noise is tuned on the headline metric (RMSE after 20 minutes, starts 0 and ±20%) over a
#   grid wide enough that the best point is inside it.
# Tuned on pool files only, for HG2 and for the Panasonic cell, with the same profiles as 01
# and 11. CPU, about 15 minutes per cell on 6 processes.
# Run from the repo root: python scripts/01b_ekf_v2.py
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

OUT = Path("results/01b_ekf_v2")
config = {
    "q_soc": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
    "q_bias": [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],  # 1e-5 up added when Panasonic picked the edge, twice
    "r_v": [1, 3, 10, 30, 100, 300, 1000, 3000, 10000],  # × each circuit's squared fit error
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
    work["circuit_at"] = train.cell_temp_circuits(pool)
    work["ocv_tables"] = spec["ocv_tables"]()
    work["runs"] = [(data.corrupt_inputs(r, data.test_rng(r)), int(np.argmax(r["soc"] <= 0.8)))
                    for r in pool if r["profile"] in spec["profiles"]]


def score(noise):
    q_soc, q_bias, r_v = noise
    errs = []
    for run, start in work["runs"]:
        for off in config["offsets"]:
            soc0 = float(np.clip(run["soc"][start] + off, 0, 1))
            est = ecm.run_ekf_v2(run, start, soc0, work["circuit_at"], work["ocv_tables"], q_soc, q_bias, r_v)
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
