# How much two undocumented-until-now choices in the scheduled 1-RC EKF (ekf_tsched in 09 and 13) matter.
#   as_scored: the filter the paper tabulates. Its RC voltage starts at zero at 80% SoC, and its noise was
#     tuned (01, 11) on whole-run error from +-20-point starts with the fixed-circuit filter.
#   warm: the same noise, with the RC voltage started from the earlier current, as the 2-RC filter does.
#   retuned: warm, with noise tuned on the headline metric over the scheduled filter, on pool files only.
# Writes results/17c_ekf_sensitivity/results.csv (one row per cell, budget, draw, variant, test file and start).
# CPU, about 4 minutes on 14 processes. Run from the repo root: python scripts/17c_ekf_sensitivity.py
import json
import os
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics

OUT = Path("results/17c_ekf_sensitivity")
OFFSETS = [0.0, -0.2, 0.2]
GRID = {"q_soc": [1e-12, 1e-10, 1e-8, 1e-6], "q_bias": [0.0, 1e-8, 1e-6, 1e-4], "r_v": [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]}
CELLS = {
    "HG2": {"runs": data.hg2_drive_runs, "is_test": data.is_test, "profiles": ["UDDS", "Mixed1"],
            "ocv": data.hg2_ocv_tables, "noise": lambda: {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}},
    "Panasonic": {"runs": data.pana_drive_runs, "is_test": data.pana_is_test, "profiles": ["UDDS", "Cycle_1"],
                  "ocv": lambda: {25: data.pana_ocv_table()[1]},
                  "noise": lambda: json.loads(Path("results/11_panasonic/ekf_noise.json").read_text())},
}
work = {}  # filled once per worker process


def setup():
    for cell, spec in CELLS.items():
        runs = spec["runs"]()
        pool = [r for r in runs if not spec["is_test"](r)]
        work[cell] = {"pool": pool, "test": [r for r in runs if spec["is_test"](r)], "ocv": spec["ocv"](),
                      "tune": [r for r in pool if r["profile"] in spec["profiles"]], "circuits": train.hg2_circuits(pool)}


def errors(clean, circuit_at, ocv_tables, noise, warm):
    """RMSE after 20 minutes from each start, on the same corrupted inputs as 09 and 13."""
    run = data.corrupt_inputs(clean, data.test_rng(clean))
    start = int(np.argmax(clean["soc"] <= 0.8))
    schedule = ecm.temperature_schedule(run["T"][start:], circuit_at, ocv_tables)
    m = schedule[0][0]
    v1_0 = float(m["r1"] * ecm.rc_current(run["I"][:start], m["tau"])[-1]) if warm else 0.0
    tail = {k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
    ref = clean["soc"][start:]
    return [soc_metrics(ecm.run_ekf(tail, float(np.clip(ref[0] + off, 0, 1)), m, **noise, schedule=schedule, v1_0=v1_0),
                        ref)["rmse_settled"] for off in OFFSETS]


def tune(job):
    cell, noise = job
    w = work[cell]
    return cell, noise, float(np.mean([errors(r, w["circuits"], w["ocv"], noise, True) for r in w["tune"]]))


def score(job):
    cell, n_files, seed, variant, noise = job
    w = work[cell]
    files = [w["pool"][i] for i in np.random.default_rng([seed, n_files]).choice(len(w["pool"]), n_files, replace=False)]
    circuit_at = train.hg2_circuits(files)
    return [{"cell": cell, "n": n_files, "seed": seed, "variant": variant, "name": r["name"], "off": off, "rmse": e}
            for r in w["test"] for off, e in zip(OFFSETS, errors(r, circuit_at, w["ocv"], noise, variant != "as_scored"))]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(min(14, os.cpu_count() or 1), initializer=setup) as p:
        tuned = p.map(tune, [(c, dict(zip(GRID, g))) for c in CELLS for g in product(*GRID.values())], chunksize=1)
        jobs = []
        for cell, spec in CELLS.items():
            best = min((t for t in tuned if t[0] == cell), key=lambda t: t[2])
            print(f"{cell}: scored noise {spec['noise']()}, retuned {best[1]} (pool RMSE {best[2] * 100:.2f}%)")
            jobs += [(cell, n, s, v, best[1] if v == "retuned" else spec["noise"]())
                     for n in [1, 2, 4, 8] for s in range(5) for v in ["as_scored", "warm", "retuned"]]
        rows = pd.DataFrame(sum(p.map(score, jobs, chunksize=1), []))
    rows.to_csv(OUT / "results.csv", index=False)
    print((rows.pivot_table(index=["cell", "variant"], columns="n", values="rmse") * 100).round(2).to_string())
